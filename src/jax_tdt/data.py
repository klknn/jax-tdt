"""AN4 corpus downloading, NIST SPHERE loading, character tokenization, and batching."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import re
import tarfile
from typing import SupportsIndex
import urllib.request

import grain.python as pygrain
import numpy as np

from jax_tdt.features import (
    FeatureConfig,
    LogMelFeatureExtractor,
    SpeedPerturbAugment,
)
from jax_tdt.protocols import (
    FeatureExtractor,
    Tokenizer,
    WaveformAugment,
)

AN4_URL = "https://dldata-public.s3.us-east-2.amazonaws.com/an4_sphere.tar.gz"


class CharTokenizer:
    """Character-level tokenizer for AN4 (blank=0, space=1, A-Z=2..27).

    Satisfies `jax_tdt.protocols.Tokenizer`.
    """

    BLANK_TOKEN = "<blank>"

    def __init__(self, chars: str = " ABCDEFGHIJKLMNOPQRSTUVWXYZ") -> None:
        self.blank_id = 0
        self.id_to_token: list[str] = [self.BLANK_TOKEN] + list(chars)
        self.token_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.id_to_token)
        }

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode(self, text: str) -> list[int]:
        normalized = " ".join(text.strip().upper().split())
        ids: list[int] = []
        for ch in normalized:
            if ch not in self.token_to_id:
                raise ValueError(
                    f"Unsupported character {ch!r} in text {text!r}"
                )
            ids.append(self.token_to_id[ch])
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        chars = [
            self.id_to_token[i]
            for i in ids
            if i != self.blank_id and 0 <= i < len(self.id_to_token)
        ]
        return "".join(chars)


@dataclass(frozen=True)
class Utterance:
    """Single AN4 utterance with pre-extracted acoustic features and target IDs."""

    utt_id: str
    speaker: str
    text: str
    feats: np.ndarray  # float32 (T, F)
    target_ids: np.ndarray  # int32 (U,)


@dataclass(frozen=True)
class Batch:
    """Padded mini-batch ready for JAX/Flax training."""

    feats: np.ndarray  # float32 (B, T_max, F)
    feat_lengths: np.ndarray  # int32 (B,)
    targets: np.ndarray  # int32 (B, U_max)
    target_lengths: np.ndarray  # int32 (B,)
    texts: tuple[str, ...]
    utt_ids: tuple[str, ...]


def read_nist_sphere(path: str | os.PathLike[str]) -> tuple[np.ndarray, int]:
    """Read an uncompressed 16-bit PCM NIST SPHERE (.sph) audio file."""
    with open(path, "rb") as f:
        magic = f.readline().decode("ascii").strip()
        if magic != "NIST_1A":
            raise ValueError(
                f"Not a NIST_1A SPHERE file: {path} (got {magic!r})"
            )
        header_size = int(f.readline().decode("ascii").strip())
        f.seek(0)
        header_bytes = f.read(header_size)
        pcm_bytes = f.read()

    header_text = header_bytes.decode("ascii", errors="ignore")
    sample_rate = 16000
    byte_format = "01"
    sample_n_bytes = 2
    sample_coding = "pcm"

    for line in header_text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 3:
            key, val = parts[0], parts[2]
            if key == "sample_rate":
                sample_rate = int(val)
            elif key == "sample_byte_format":
                byte_format = val
            elif key == "sample_n_bytes":
                sample_n_bytes = int(val)
            elif key == "sample_coding":
                sample_coding = val.lower()

    if sample_coding != "pcm" or sample_n_bytes != 2:
        raise ValueError(
            f"Unsupported SPHERE format in {path}: coding={sample_coding}, n_bytes={sample_n_bytes}"
        )

    dtype = "<i2" if byte_format == "01" else ">i2"
    samples = np.frombuffer(pcm_bytes, dtype=dtype).astype(np.float32) / 32768.0
    return samples, sample_rate


def download_an4(data_dir: str | os.PathLike[str] = "data") -> Path:
    """Download and extract CMU AN4 corpus if not already present."""
    root = Path(data_dir)
    an4_dir = root / "an4"
    marker = an4_dir / "etc" / "an4_train.fileids"
    if marker.exists():
        return an4_dir

    root.mkdir(parents=True, exist_ok=True)
    archive = root / "an4_sphere.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(AN4_URL, archive)

    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=root)

    if archive.exists():
        archive.unlink()
    return an4_dir


def _parse_an4_manifest(
    an4_dir: Path, split: str
) -> list[tuple[str, str, Path, str]]:
    """Parse AN4 fileids and transcription files for 'train' or 'test'."""
    fileids_path = an4_dir / "etc" / f"an4_{split}.fileids"
    trans_path = an4_dir / "etc" / f"an4_{split}.transcription"

    with open(fileids_path, encoding="utf-8") as f:
        fileids = [line.strip() for line in f if line.strip()]
    with open(trans_path, encoding="utf-8") as f:
        trans_lines = [line.strip() for line in f if line.strip()]

    if len(fileids) != len(trans_lines):
        raise ValueError(
            f"Mismatched AN4 {split} manifest: {len(fileids)} fileids vs {len(trans_lines)} transcripts"
        )

    entries: list[tuple[str, str, Path, str]] = []
    for fid, tline in zip(fileids, trans_lines, strict=True):
        match = re.match(r"^(.*)\(([^()]+)\)\s*$", tline)
        if not match:
            raise ValueError(
                f"Could not parse AN4 transcription line: {tline!r}"
            )
        raw_text = match.group(1).replace("<s>", "").replace("</s>", "")
        text = " ".join(raw_text.strip().upper().split())
        utt_id = match.group(2).strip()
        parts = fid.split("/")
        speaker = parts[1] if len(parts) >= 2 else "unknown"
        wav_path = an4_dir / "wav" / f"{fid}.sph"
        entries.append((utt_id, speaker, wav_path, text))
    return entries


def load_an4_datasets(
    data_dir: str | os.PathLike[str] = "data",
    tokenizer: Tokenizer | None = None,
    feature_extractor: FeatureExtractor | None = None,
    waveform_augment: WaveformAugment | None = None,
    feature_config: FeatureConfig | None = None,
    val_speakers: int = 6,
    speed_factors: tuple[float, ...] = (0.9, 1.0, 1.1),
    seed: int = 42,
) -> tuple[list[Utterance], list[Utterance], list[Utterance], Tokenizer]:
    """Load AN4 train, speaker-disjoint val, and official test splits.

    Accepts protocol-typed `tokenizer`, `feature_extractor`, and
    `waveform_augment` (applied strictly to the training split).
    """
    an4_dir = download_an4(data_dir)
    tok: Tokenizer = tokenizer if tokenizer is not None else CharTokenizer()
    extractor: FeatureExtractor = (
        feature_extractor
        if feature_extractor is not None
        else LogMelFeatureExtractor(feature_config or FeatureConfig())
    )
    wav_aug: WaveformAugment = (
        waveform_augment
        if waveform_augment is not None
        else SpeedPerturbAugment(factors=speed_factors)
    )

    train_manifest = _parse_an4_manifest(an4_dir, "train")
    test_manifest = _parse_an4_manifest(an4_dir, "test")

    speakers = sorted({spk for _, spk, _, _ in train_manifest})
    rng = np.random.default_rng(seed)
    rng.shuffle(speakers)
    val_speaker_set = (
        set(speakers[:val_speakers]) if val_speakers > 0 else set()
    )

    train_utts: list[Utterance] = []
    val_utts: list[Utterance] = []
    test_utts: list[Utterance] = []

    for utt_id, speaker, wav_path, text in train_manifest:
        wav, sr = read_nist_sphere(wav_path)
        if sr != extractor.sample_rate:
            raise ValueError(
                f"Expected {extractor.sample_rate}Hz audio, got {sr}Hz in {wav_path}"
            )
        target_ids = np.array(tok.encode(text), dtype=np.int32)

        if speaker in val_speaker_set:
            feats = extractor(wav)
            val_utts.append(Utterance(utt_id, speaker, text, feats, target_ids))
        else:
            for suffix, aug_wav in wav_aug(wav):
                feats = extractor(aug_wav)
                train_utts.append(
                    Utterance(
                        f"{utt_id}{suffix}", speaker, text, feats, target_ids
                    )
                )

    for utt_id, speaker, wav_path, text in test_manifest:
        wav, sr = read_nist_sphere(wav_path)
        if sr != extractor.sample_rate:
            raise ValueError(
                f"Expected {extractor.sample_rate}Hz audio, got {sr}Hz in {wav_path}"
            )
        feats = extractor(wav)
        target_ids = np.array(tok.encode(text), dtype=np.int32)
        test_utts.append(Utterance(utt_id, speaker, text, feats, target_ids))

    return train_utts, val_utts, test_utts, tok


def _snap_to_bucket(
    length: int, buckets: tuple[int, ...], multiple: int
) -> int:
    for b in buckets:
        if length <= b:
            return b
    return ((length + multiple - 1) // multiple) * multiple


def collate_utterances(
    utterances: Sequence[Utterance],
    pad_token_id: int = 0,
    time_buckets: tuple[int, ...] = (256, 448, 704),
    target_buckets: tuple[int, ...] = (32, 64),
) -> Batch:
    """Pad a list of utterances onto fixed bucket shapes to minimize XLA recompilations."""
    batch_size = len(utterances)
    feat_dim = utterances[0].feats.shape[1]
    raw_t_max = max(u.feats.shape[0] for u in utterances)
    raw_u_max = max(max(len(u.target_ids) for u in utterances), 1)

    t_max = _snap_to_bucket(raw_t_max, time_buckets, multiple=64)
    u_max = _snap_to_bucket(raw_u_max, target_buckets, multiple=16)

    feats = np.zeros((batch_size, t_max, feat_dim), dtype=np.float32)
    feat_lengths = np.zeros((batch_size,), dtype=np.int32)
    targets = np.full((batch_size, u_max), pad_token_id, dtype=np.int32)
    target_lengths = np.zeros((batch_size,), dtype=np.int32)

    for i, utt in enumerate(utterances):
        t_len = utt.feats.shape[0]
        u_len = len(utt.target_ids)
        feats[i, :t_len, :] = utt.feats
        feat_lengths[i] = t_len
        targets[i, :u_len] = utt.target_ids
        target_lengths[i] = u_len

    return Batch(
        feats=feats,
        feat_lengths=feat_lengths,
        targets=targets,
        target_lengths=target_lengths,
        texts=tuple(u.text for u in utterances),
        utt_ids=tuple(u.utt_id for u in utterances),
    )


def iterate_batches(
    utterances: Sequence[Utterance],
    batch_size: int,
    rng: np.random.Generator | None = None,
    shuffle: bool = True,
    bucket_sort: bool = True,
    drop_last: bool = False,
    pad_token_id: int = 0,
) -> Iterator[Batch]:
    """Yield padded mini-batches with optional length-bucketed shuffling."""
    indices = np.arange(len(utterances))
    if shuffle and rng is not None:
        if bucket_sort:
            lengths = np.array(
                [u.feats.shape[0] for u in utterances], dtype=np.float32
            )
            noisy_lengths = lengths + rng.uniform(
                -15.0, 15.0, size=len(lengths)
            )
            indices = np.argsort(noisy_lengths)
            batches_idx = [
                indices[i : i + batch_size]
                for i in range(0, len(indices), batch_size)
                if (not drop_last)
                or (len(indices[i : i + batch_size]) == batch_size)
            ]
            batch_order = rng.permutation(len(batches_idx))
            for b_i in batch_order:
                yield collate_utterances(
                    [utterances[int(idx)] for idx in batches_idx[int(b_i)]],
                    pad_token_id=pad_token_id,
                )
            return
        rng.shuffle(indices)

    for i in range(0, len(indices), batch_size):
        chunk_idx = indices[i : i + batch_size]
        if drop_last and len(chunk_idx) < batch_size:
            continue
        chunk = [utterances[int(idx)] for idx in chunk_idx]
        yield collate_utterances(chunk, pad_token_id=pad_token_id)


class UtteranceDataSource(pygrain.RandomAccessDataSource):
    """pygrain RandomAccessDataSource wrapping a sequence of utterances."""

    def __init__(self, utterances: Sequence[Utterance]) -> None:
        self._utterances = list(utterances)

    def __len__(self) -> int:
        return len(self._utterances)

    def __getitem__(self, record_key: SupportsIndex) -> Utterance:
        return self._utterances[int(record_key)]


class GrainDataLoader:
    """pygrain-backed dataloader satisfying `DataLoader`."""

    def __init__(
        self,
        utterances: Sequence[Utterance],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
        pad_token_id: int = 0,
        time_buckets: tuple[int, ...] = (256, 448, 704),
        target_buckets: tuple[int, ...] = (32, 64),
        worker_count: int = 0,
    ) -> None:
        self._source = UtteranceDataSource(utterances)
        self._batch_size = batch_size
        self._shuffle = shuffle
        self._drop_last = drop_last
        self._base_seed = seed
        self._epoch = 0
        self._pad_token_id = pad_token_id
        self._time_buckets = time_buckets
        self._target_buckets = target_buckets
        self._worker_count = worker_count

    def __len__(self) -> int:
        n = len(self._source)
        if self._drop_last:
            return n // self._batch_size
        return (n + self._batch_size - 1) // self._batch_size

    def __iter__(self) -> Iterator[Batch]:
        epoch_seed = self._base_seed + self._epoch
        self._epoch += 1

        def _batch_fn(records: Sequence[Utterance]) -> Batch:
            return collate_utterances(
                records,
                pad_token_id=self._pad_token_id,
                time_buckets=self._time_buckets,
                target_buckets=self._target_buckets,
            )

        sampler = pygrain.IndexSampler(
            num_records=len(self._source),
            num_epochs=1,
            shard_options=pygrain.NoSharding(),
            shuffle=self._shuffle,
            seed=epoch_seed,
        )
        loader = pygrain.DataLoader(
            data_source=self._source,
            sampler=sampler,
            operations=[
                pygrain.Batch(
                    batch_size=self._batch_size,
                    drop_remainder=self._drop_last,
                    batch_fn=_batch_fn,
                )
            ],
            worker_count=self._worker_count,
        )
        return iter(loader)
