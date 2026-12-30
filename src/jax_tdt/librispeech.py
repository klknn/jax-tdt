"""LibriSpeech corpus downloading, manifest parsing, and lazy pygrain dataloader."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tarfile
from typing import SupportsIndex
import urllib.request

import grain.python as pygrain
import numpy as np
import soundfile as sf

from jax_tdt.data import Batch, Utterance, collate_utterances
from jax_tdt.features import (
    FeatureConfig,
    LogMelFeatureExtractor,
    speed_perturb,
)
from jax_tdt.protocols import FeatureExtractor, Tokenizer

LIBRISPEECH_BASE_URL = "https://www.openslr.org/resources/12"
LIBRISPEECH_SPLITS = (
    "dev-clean",
    "dev-other",
    "test-clean",
    "test-other",
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
)


@dataclass(frozen=True)
class LibriSpeechRecord:
    """Lightweight metadata entry for lazy on-the-fly LibriSpeech loading."""

    utt_id: str
    speaker: str
    audio_path: Path
    text: str
    duration_sec: float


def download_librispeech_split(
    split: str,
    data_dir: str | os.PathLike[str] = "data/librispeech",
    keep_archive: bool = False,
) -> Path:
    """Download and extract a LibriSpeech split if not already present."""
    if split not in LIBRISPEECH_SPLITS:
        raise ValueError(
            f"Unknown LibriSpeech split {split!r}; expected one of {LIBRISPEECH_SPLITS}"
        )
    root = Path(data_dir)
    split_dir = root / "LibriSpeech" / split
    if split_dir.exists() and any(split_dir.rglob("*.trans.txt")):
        return split_dir

    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{split}.tar.gz"
    url = f"{LIBRISPEECH_BASE_URL}/{split}.tar.gz"
    if not archive.exists():
        print(f"Downloading {url} -> {archive} ...", flush=True)
        urllib.request.urlretrieve(url, archive)

    print(f"Extracting {archive} -> {root} ...", flush=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=root)

    if not keep_archive and archive.exists():
        archive.unlink()
    return split_dir


def parse_librispeech_split(
    split_dir: str | os.PathLike[str],
    max_duration_sec: float | None = 16.7,
    min_duration_sec: float = 0.3,
    use_cache: bool = True,
) -> list[LibriSpeechRecord]:
    """Scan a LibriSpeech split directory (with optional JSON manifest cache) and filter by duration."""
    root = Path(split_dir)
    cache_path = root.parent / f".manifest_{root.name}.json"

    all_records: list[LibriSpeechRecord] = []
    if use_cache and cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        for item in cached:
            all_records.append(
                LibriSpeechRecord(
                    utt_id=str(item["utt_id"]),
                    speaker=str(item["speaker"]),
                    audio_path=root / str(item["rel_path"]),
                    text=str(item["text"]),
                    duration_sec=float(item["duration_sec"]),
                )
            )
    else:
        cache_entries = []
        for trans_file in sorted(root.rglob("*.trans.txt")):
            chapter_dir = trans_file.parent
            speaker = chapter_dir.parent.name
            with open(trans_file, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(" ", maxsplit=1)
                    if len(parts) != 2:
                        continue
                    utt_id, raw_text = parts
                    audio_path = chapter_dir / f"{utt_id}.flac"
                    if not audio_path.exists():
                        continue
                    info = sf.info(str(audio_path))
                    dur = float(info.duration)
                    text = " ".join(raw_text.strip().upper().split())
                    all_records.append(
                        LibriSpeechRecord(
                            utt_id=utt_id,
                            speaker=speaker,
                            audio_path=audio_path,
                            text=text,
                            duration_sec=dur,
                        )
                    )
                    cache_entries.append(
                        {
                            "utt_id": utt_id,
                            "speaker": speaker,
                            "rel_path": str(audio_path.relative_to(root)),
                            "text": text,
                            "duration_sec": dur,
                        }
                    )
        if use_cache and cache_entries:
            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(cache_entries, f)
            except OSError:
                pass

    return [
        r
        for r in all_records
        if r.duration_sec >= min_duration_sec
        and (max_duration_sec is None or r.duration_sec <= max_duration_sec)
    ]


class LibriSpeechDataSource(pygrain.RandomAccessDataSource):
    """Lazy pygrain RandomAccessDataSource reading LibriSpeech FLAC audio on demand."""

    def __init__(self, records: Sequence[LibriSpeechRecord]) -> None:
        self._records = list(records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, record_key: SupportsIndex) -> LibriSpeechRecord:
        return self._records[int(record_key)]


class _ExtractUtteranceTransform(pygrain.RandomMapTransform):
    """pygrain RandomMapTransform: load FLAC, optional speed perturb, fbank, tokenize."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        feature_extractor: FeatureExtractor,
        speed_factors: tuple[float, ...] = (1.0,),
    ) -> None:
        self._tokenizer = tokenizer
        self._extractor = feature_extractor
        self._speed_factors = speed_factors

    def random_map(  # type: ignore[override]
        self,
        element: LibriSpeechRecord,
        rng: np.random.Generator,
    ) -> Utterance:
        wav, sr = sf.read(str(element.audio_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != self._extractor.sample_rate:
            raise ValueError(
                f"Expected {self._extractor.sample_rate}Hz audio, got {sr}Hz in {element.audio_path}"
            )
        if len(self._speed_factors) > 1:
            factor = float(
                self._speed_factors[
                    int(rng.integers(0, len(self._speed_factors)))
                ]
            )
            wav = speed_perturb(wav, factor)
        elif (
            len(self._speed_factors) == 1
            and abs(self._speed_factors[0] - 1.0) > 1e-6
        ):
            wav = speed_perturb(wav, self._speed_factors[0])

        feats = self._extractor(wav)
        target_ids = np.array(
            self._tokenizer.encode(element.text), dtype=np.int32
        )
        return Utterance(
            utt_id=element.utt_id,
            speaker=element.speaker,
            text=element.text,
            feats=feats,
            target_ids=target_ids,
        )


class _ExtractedLibriSpeechSource(pygrain.RandomAccessDataSource):
    """Thread-safe pygrain data source performing FLAC decode + fbank inside ReadOptions threads.

    Running audio decoding, speed perturbation, and Log-Mel extraction inside
    `__getitem__` allows `pygrain.ReadOptions(num_threads=...)` to parallelize
    CPU preprocessing across threads with zero multiprocessing pickling overhead.
    """

    def __init__(
        self,
        records: Sequence[LibriSpeechRecord],
        tokenizer: Tokenizer,
        feature_extractor: FeatureExtractor,
        speed_factors: tuple[float, ...] = (1.0,),
        epoch_seed: int = 42,
    ) -> None:
        self._records = list(records)
        self._tokenizer = tokenizer
        self._extractor = feature_extractor
        self._speed_factors = speed_factors
        self._epoch_seed = int(epoch_seed)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, record_key: SupportsIndex) -> Utterance:
        idx = int(record_key)
        element = self._records[idx]
        wav, sr = sf.read(str(element.audio_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != self._extractor.sample_rate:
            raise ValueError(
                f"Expected {self._extractor.sample_rate}Hz audio, got {sr}Hz in {element.audio_path}"
            )
        if len(self._speed_factors) > 1:
            rng = np.random.default_rng([self._epoch_seed, idx])
            factor = float(
                self._speed_factors[
                    int(rng.integers(0, len(self._speed_factors)))
                ]
            )
            wav = speed_perturb(wav, factor)
        elif (
            len(self._speed_factors) == 1
            and abs(self._speed_factors[0] - 1.0) > 1e-6
        ):
            wav = speed_perturb(wav, self._speed_factors[0])

        feats = self._extractor(wav)
        target_ids = np.array(
            self._tokenizer.encode(element.text), dtype=np.int32
        )
        return Utterance(
            utt_id=element.utt_id,
            speaker=element.speaker,
            text=element.text,
            feats=feats,
            target_ids=target_ids,
        )


class GrainLibriSpeechDataLoader:
    """Lazy pygrain dataloader for LibriSpeech satisfying `DataLoader`."""

    def __init__(
        self,
        records: Sequence[LibriSpeechRecord],
        tokenizer: Tokenizer,
        feature_extractor: FeatureExtractor | None = None,
        batch_size: int = 8,
        shuffle: bool = True,
        bucket_sort: bool = True,
        drop_last: bool = False,
        speed_factors: tuple[float, ...] = (1.0,),
        seed: int = 42,
        time_buckets: tuple[int, ...] = (512, 1024, 1536, 1920),
        target_buckets: tuple[int, ...] = (64, 128),
        worker_count: int = 0,
        read_threads: int = 8,
        prefetch_buffer_size: int = 128,
    ) -> None:
        self._records = list(records)
        self._source = LibriSpeechDataSource(self._records)
        self._tokenizer = tokenizer
        self._extractor = feature_extractor or LogMelFeatureExtractor(
            FeatureConfig()
        )
        self._batch_size = batch_size
        self._shuffle = shuffle
        self._bucket_sort = bucket_sort
        self._drop_last = drop_last
        self._speed_factors = speed_factors
        self._base_seed = seed
        self._epoch = 0
        self._time_buckets = time_buckets
        self._target_buckets = target_buckets
        self._worker_count = worker_count
        self._read_threads = read_threads
        self._prefetch_buffer_size = prefetch_buffer_size

    def __len__(self) -> int:
        n = len(self._records)
        if self._drop_last:
            return n // self._batch_size
        return (n + self._batch_size - 1) // self._batch_size

    def _epoch_ordered_records(
        self, epoch_seed: int
    ) -> list[LibriSpeechRecord]:
        """Group utterances of similar duration with random jitter, then shuffle batches."""
        rng = np.random.default_rng(epoch_seed)
        durations = np.array(
            [r.duration_sec for r in self._records], dtype=np.float32
        )
        noisy = durations + rng.uniform(-1.0, 1.0, size=len(durations)).astype(
            np.float32
        )
        order = np.argsort(noisy)

        bsz = self._batch_size
        chunks = [
            order[i : i + bsz]
            for i in range(0, len(order), bsz)
            if (not self._drop_last) or (len(order[i : i + bsz]) == bsz)
        ]
        chunk_perm = rng.permutation(len(chunks))
        ordered: list[LibriSpeechRecord] = []
        for ci in chunk_perm:
            for idx in chunks[int(ci)]:
                ordered.append(self._records[int(idx)])
        return ordered

    def __iter__(self) -> Iterator[Batch]:
        epoch_seed = self._base_seed + self._epoch
        self._epoch += 1

        def _batch_fn(utterances: Sequence[Utterance]) -> Batch:
            return collate_utterances(
                utterances,
                pad_token_id=self._tokenizer.blank_id,
                time_buckets=self._time_buckets,
                target_buckets=self._target_buckets,
            )

        if self._shuffle and self._bucket_sort and len(self._records) > 0:
            epoch_records = self._epoch_ordered_records(epoch_seed)
            sampler_shuffle = False
        else:
            epoch_records = self._records
            sampler_shuffle = self._shuffle

        if self._worker_count == 0:
            epoch_source: pygrain.RandomAccessDataSource = (
                _ExtractedLibriSpeechSource(
                    epoch_records,
                    tokenizer=self._tokenizer,
                    feature_extractor=self._extractor,
                    speed_factors=self._speed_factors,
                    epoch_seed=epoch_seed,
                )
            )
            ops: list[pygrain.Transformation | pygrain.Operation] = [
                pygrain.Batch(
                    batch_size=self._batch_size,
                    drop_remainder=self._drop_last,
                    batch_fn=_batch_fn,
                ),
            ]
            read_opts = pygrain.ReadOptions(
                num_threads=self._read_threads,
                prefetch_buffer_size=self._prefetch_buffer_size,
            )
        else:
            epoch_source = LibriSpeechDataSource(epoch_records)
            extract_op = _ExtractUtteranceTransform(
                tokenizer=self._tokenizer,
                feature_extractor=self._extractor,
                speed_factors=self._speed_factors,
            )
            ops = [
                extract_op,
                pygrain.Batch(
                    batch_size=self._batch_size,
                    drop_remainder=self._drop_last,
                    batch_fn=_batch_fn,
                ),
            ]
            read_opts = None

        sampler = pygrain.IndexSampler(
            num_records=len(epoch_source),
            num_epochs=1,
            shard_options=pygrain.NoSharding(),
            shuffle=sampler_shuffle,
            seed=epoch_seed,
        )
        loader = pygrain.DataLoader(
            data_source=epoch_source,
            sampler=sampler,
            operations=ops,
            worker_count=self._worker_count,
            read_options=read_opts,
        )
        return iter(loader)
