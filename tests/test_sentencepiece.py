"""Tests for SentencePieceTokenizer and LibriSpeech pygrain loader."""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import soundfile as sf

from jax_tdt.librispeech import (
    GrainLibriSpeechDataLoader,
    parse_librispeech_split,
)
from jax_tdt.protocols import DataLoader, Tokenizer
from jax_tdt.tokenizer import SentencePieceTokenizer


def test_sentencepiece_tokenizer_protocol_and_roundtrip(tmp_path: Path) -> None:
    corpus = [
        "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG",
        "SHE SELLS SEASHELLS BY THE SEASHORE",
        "TOKEN AND DURATION TRANSDUCER IN FLAX LINEN",
        "LIBRISPEECH AUTOMATIC SPEECH RECOGNITION BENCHMARK",
    ] * 10
    tok = SentencePieceTokenizer.train(
        corpus,
        model_prefix=tmp_path / "spm_test",
        vocab_size=48,
        model_type="bpe",
    )
    assert isinstance(tok, Tokenizer)
    assert tok.blank_id == 0
    assert tok.vocab_size == 49  # 48 pieces + blank

    ids = tok.encode("the quick brown fox")
    assert len(ids) > 0
    assert all(0 < i < tok.vocab_size for i in ids)
    # Blank tokens interleaved into decode should be ignored cleanly
    assert tok.decode([0, ids[0], 0, *ids[1:], 0]) == "THE QUICK BROWN FOX"

    # Pickling must work for pygrain multiprocessing workers
    restored = pickle.loads(pickle.dumps(tok))
    assert restored.encode("the quick brown fox") == ids
    assert restored.decode(ids) == "THE QUICK BROWN FOX"


def test_librispeech_parse_and_grain_loader(tmp_path: Path) -> None:
    # Create a tiny synthetic LibriSpeech-layout directory with 4 FLAC utterances
    chapter = tmp_path / "LibriSpeech" / "dev-clean" / "100" / "200"
    chapter.mkdir(parents=True)
    texts = [
        ("100-200-0000", "HELLO WORLD"),
        ("100-200-0001", "GOOD MORNING"),
        ("100-200-0002", "SPEECH RECOGNITION"),
        ("100-200-0003", "TRANSDUCER MODEL"),
    ]
    sr = 16000
    with open(chapter / "100-200.trans.txt", "w", encoding="utf-8") as f:
        for uid, txt in texts:
            f.write(f"{uid} {txt}\n")
            wav = (
                np.random.default_rng(0)
                .normal(scale=0.05, size=(sr,))
                .astype(np.float32)
            )
            sf.write(str(chapter / f"{uid}.flac"), wav, sr)

    records = parse_librispeech_split(tmp_path / "LibriSpeech" / "dev-clean")
    assert len(records) == 4

    tok = SentencePieceTokenizer.train(
        [t for _, t in texts] * 10,
        model_prefix=tmp_path / "spm_ls",
        vocab_size=32,
        model_type="bpe",
    )
    loader = GrainLibriSpeechDataLoader(
        records,
        tokenizer=tok,
        batch_size=2,
        shuffle=True,
        bucket_sort=True,
        drop_last=True,
        speed_factors=(0.9, 1.0, 1.1),
        time_buckets=(128, 256),
        target_buckets=(16, 32),
    )
    assert isinstance(loader, DataLoader)
    assert len(loader) == 2
    batches = list(loader)
    assert len(batches) == 2
    assert batches[0].feats.shape[0] == 2
    assert batches[0].feats.shape[2] == 80
    assert batches[0].targets.shape[0] == 2
    # Ensure all 4 unique utterances are covered in one epoch
    seen_utts = {uid for b in batches for uid in b.utt_ids}
    assert seen_utts == {uid for uid, _ in texts}
