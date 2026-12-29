# AGENTS.md — jax-tdt Handoff & Development Guide

This repository implements **Token-and-Duration Transducer (TDT)** (Xu et al., ICML 2023) in **Flax Linen** with **jaxtyping** static (`pyright`) and dynamic (`typeguard`) shape/dtype checking.

---

## 1. Hard Constraints & Coding Conventions

- **No `beartype`**: Use `jaxtyping` + `typeguard==2.13.3` via `jax_tdt.types.typechecked`. Do **not** introduce `beartype`.
- **Protocol-based loose coupling**: Keep encoder, prediction network, joiner, tokenizer, feature extractor, waveform/feature augmentations, and dataloaders decoupled via `@runtime_checkable` `Protocol`s in `src/jax_tdt/protocols.py`.
- **Dataloading**: Use `grain.python` (`pygrain`) for dataloaders (`GrainDataLoader` for AN4, `GrainLibriSpeechDataLoader` for lazy LibriSpeech loading).
- **Type & test checks**: Always keep `pyright` at `0 errors, 0 warnings` and `pytest` passing before committing.

---

## 2. Repository Map

- `src/jax_tdt/protocols.py` — Structural `Protocol` definitions for all swappable components.
- `src/jax_tdt/types.py` — `jaxtyping` aliases and `typechecked` decorator (`typeguard`).
- `src/jax_tdt/loss.py` — Exact Forward-Backward TDT loss (`jax.lax.scan` + $O(\log U)$ `associative_scan` for $d=0$ transitions, closed-form `custom_vjp`, $\sigma$ logit under-normalization, FastEmit $\lambda$).
- `src/jax_tdt/encoder.py` — `Conv2dSubsampling` (4x/8x causal/non-causal), `build_attention_mask` (`causal`, `left_context`, `right_context`, `padding_mask`), `RoPEMultiHeadAttention`, `TransformerEncoder`, `ConformerConvModule`, `ConformerEncoderLayer`, `ConformerEncoder` (all supporting `bfloat16` compute with `float32` params/softmax).
- `src/jax_tdt/predictor.py` — `StatelessPredictionNetwork` (embedding-only) and `LSTMPredictionNetwork` (multi-layer LSTM, exact `__call__` / `init_state` / `step` equivalence).
- `src/jax_tdt/joiner.py` — `TDTJoiner` (outputs separate token and duration logits).
- `src/jax_tdt/model.py` — `TDTConfig`, `TDTModel`, `build_tdt_model`.
- `src/jax_tdt/decoding.py` — `tdt_greedy_decode`, `tdt_beam_search` (time-synchronous beam search with `logaddexp` prefix merging and predictor state caching), `decode_dataset`.
- `src/jax_tdt/features.py` — `LogMelFeatureExtractor` (80-dim Log-Mel + CMVN), `SpeedPerturbAugment`, `SpecAugment`.
- `src/jax_tdt/tokenizer.py` — `SentencePieceTokenizer` (`blank=0`, shifts SPM piece IDs by `+1`).
- `src/jax_tdt/data.py` — CMU AN4 dataset downloader, `CharTokenizer`, `GrainDataLoader`.
- `src/jax_tdt/librispeech.py` — LibriSpeech downloader, cached JSON manifest parser, lazy `GrainLibriSpeechDataLoader` with jittered length-bucketed padding (`bucket_sort=True`).
- `src/jax_tdt/checkpoint.py` — Atomic checkpoint (`save_checkpoint`/`load_checkpoint`) and resumable training-state (`save_train_state`/`load_train_state`) serialization supporting both `CharTokenizer` and `SentencePieceTokenizer`.
- `src/jax_tdt/tensorboard.py` — Lightweight `TensorBoardLogger` wrapper (`tensorboardX`) for real-time loss, LR, CER/WER, `frames/step`, duration distributions, and sample transcripts.
- `scripts/train.py` / `scripts/eval.py` — CMU AN4 training & evaluation scripts.
- `scripts/train_librispeech.py` — LibriSpeech + SentencePiece training script (defaults to streaming causal + local attention, `--resume`, `--eval-every-updates`, `--extra-dev-split`, native `--tensorboard`).
- `scripts/eval_librispeech.py` — Standalone multi-split LibriSpeech evaluation script (greedy + beam search, CER/WER, `frames/step`, duration distribution, RTF, JSON/JSONL export, optional `--tb-log-dir`).
- `scripts/tb_sync.py` — Utility to tail `history.jsonl` / logs into TensorBoard event files.
- `tests/` — Unit tests for TDT loss (`test_tdt_loss.py`), model & streaming causality/locality (`test_model.py`), decoding (`test_decoding.py`), SentencePiece & LibriSpeech loader (`test_sentencepiece.py`), checkpoint/resume (`test_checkpoint.py`), and CER/WER (`test_metrics.py`).

---

## 3. Current Progress & Handoff Status (as of 2026-12-28)

### Completed & Committed on `main`
1. **`f30abac`** — Core TDT implementation in Flax Linen + `jaxtyping` + `protocols.py` + `pygrain` + AN4 recipe.
   - Verified AN4 baseline (non-causal 6L Transformer + stateless predictor, char vocab 28, 50 epochs): val greedy **CER 3.04% / WER 4.77%** (checkpoint was trained locally; not tracked in git).
2. **`61a0c54`** — Added `SentencePieceTokenizer` and lazy `pygrain` LibriSpeech pipeline (`scripts/train_librispeech.py`, `src/jax_tdt/librispeech.py`).
3. **`0e56cd3`** — Added streaming **causal Conv2D subsampling** and **causal + local window attention** (`causal`, `left_context`, `right_context`) to `TransformerEncoder`, `TDTConfig`, `scripts/train.py`, and `scripts/train_librispeech.py`.
   - Verified `pyright` (0 errors) and `pytest` (including strict zero-future-leakage and bounded left-receptive-field tests).

### Completed Pilot & Ongoing 960h Experiment
4. **LibriSpeech tooling & evaluation pipeline**:
   - Added `src/jax_tdt/checkpoint.py`, `src/jax_tdt/tensorboard.py`, `scripts/eval_librispeech.py`, `scripts/tb_sync.py`, `tests/test_checkpoint.py`, length-bucketed `GrainLibriSpeechDataLoader`, crash-safe `--resume`, mid-epoch `--eval-every-updates`, and dual-dev `--extra-dev-split` monitoring.
   - Verified `pyright` (0 errors, 0 warnings) and `pytest` (29/29 passed).
5. **Pilot `train-clean-100` streaming TDT run** (7.07M params, `causal=True, left_context=64`, BPE-512, Epoch 22 / 19,404 updates):
   - Full `dev-clean` (2,703 utts) Greedy: **CER 8.49% / WER 20.75%** (`frames/step=2.68`, `RTF=0.0137`)
   - Full `test-clean` (2,620 utts) Greedy: **CER 8.72% / WER 21.35%** (`frames/step=2.72`, `RTF=0.0113`)
   - `test-clean` (first 400 utts) Beam-8: **CER 5.27% / WER 13.99%** (`RTF=0.1938`)
   - Full `dev-other` (2,864 utts) Greedy: **CER 21.52% / WER 42.03%** (`frames/step=2.67`, `RTF=0.0100`)
   - Full `test-other` (2,939 utts) Greedy: **CER 22.21% / WER 43.64%** (`frames/step=2.68`, `RTF=0.0099`)
   - Checkpoint backed up at `/mnt/xigmanas/work/tdt/checkpoints_ls100/best.msgpack` and locally at `checkpoints/ls100_streaming/`.
6. **Conformer + 2-layer LSTM (`8x` subsampling, `bfloat16` mixed precision) pilot (`train-clean-100`)**:
   - Added causal `ConformerEncoder`, `LSTMPredictionNetwork`, `bfloat16` compute (with `float32` master weights, softmax, and `tdt_loss`), 8x FastConformer-style causal Conv2D subsampling, tighter length buckets, persistent XLA cache, and faster `speed_perturb`. Verified `pyright` (0 errors) and `pytest` (32/32 passed).
   - 14.18M params (`8L Conformer d_model=256, conv_kernel_size=9, 8x, causal=True, left_context=32` + `2L LSTM hidden_dim=320`, `batch_size=16, grad_accum=2`), ~7.8 min/epoch (vs 10.2 min/epoch for 7.07M Transformer).
   - Epoch 16 / 14,112 updates (~127 min total, ~half the wall time of the 22-epoch Transformer pilot) beat the Transformer baseline on every full split:
     - Full `dev-clean` Greedy: **CER 8.66% / WER 19.45%** (vs 20.75%, **−1.30% WER**, `RTF=0.0135`)
     - Full `test-clean` Greedy: **CER 8.98% / WER 20.12%** (vs 21.35%, **−1.23% WER**, `RTF=0.0116`)
     - `test-clean` (400 utts) Beam-8: **CER 5.63% / WER 14.11%** (`RTF=0.1362`, 1.42x faster beam decoding)
     - Full `dev-other` Greedy: **CER 22.02% / WER 40.73%** (vs 42.03%, **−1.30% WER**, `RTF=0.0105`)
     - Full `test-other` Greedy: **CER 22.72% / WER 42.05%** (vs 43.64%, **−1.59% WER**, `RTF=0.0100`)
   - Checkpoint backed up at `/mnt/xigmanas/work/tdt/checkpoints_ls100_conformer_lstm_8x/best.msgpack` and locally at `checkpoints/ls100_conformer_lstm_8x/`.
7. **Full 960h LibriSpeech (`train-clean-100` + `train-clean-360` + `train-other-500`, 278,627 utts / 948.7h)**:
   - All 960h splits + `dev-clean`/`dev-other`/`test-clean`/`test-other` extracted & manifest-cached on local NVMe (`data/librispeech/`).
   - Earlier 7.07M Transformer+Stateless 960h run paused cleanly at Epoch 3 / `upd 25,000` (`dev-clean` 200-utt Greedy `9.25% CER / 22.20% WER`, `dev-other` `14.22% CER / 29.19% WER`; resumable in `checkpoints/ls960_streaming/`).
   - **Active 960h run:** 14.18M Conformer + 2L LSTM (`8x`, `bfloat16`, `batch_size=16, grad_accum=2`) launched in `checkpoints/ls960_conformer_lstm_8x/` (15 epochs / 130,605 updates, `--eval-every-updates 1000 --extra-dev-split dev-other`, native TensorBoard at `http://localhost:6006`).

---

## 4. Environment Setup & Verification

```bash
# Create virtual environment (Python 3.11 or 3.12)
python3 -m venv .venv
source .venv/bin/activate

# Install with CUDA 12 GPU support + dev tools (omit cuda12 for CPU-only)
pip install -U pip
pip install -e ".[cuda12,dev]"

# Static type check
pyright

# Unit tests (CPU is fast and avoids GPU memory contention)
JAX_PLATFORMS=cpu pytest
```

---

## 5. Resuming the LibriSpeech Streaming Experiment

`scripts/train_librispeech.py` automatically downloads/extracts `train-clean-100`, `dev-clean`, and `test-clean` (~7 GB total) into `--data-dir` if not already present, caches manifests, trains (or reuses) `spm_bpe_512.model` in `--save-dir`, and defaults to streaming mode (`--causal`, `--left-context 64` = 2.56s per layer at 40ms/frame).

```bash
# Default streaming run (7.07M params: 8L Transformer, d_model=256, causal=True, left_context=64, BPE 512)
python scripts/train_librispeech.py \
  --data-dir /path/to/data/librispeech \
  --save-dir /path/to/checkpoints_ls100 \
  --epochs 50 \
  --batch-size 4 \
  --grad-accum 8 \
  --eval-every 5 \
  --eval-max-utts 200 \
  --beam-size 8
```

Tips for the new machine:
- If the new machine has more GPU VRAM, increase `--batch-size` and reduce `--grad-accum` proportionally (keeping effective batch size `batch_size * grad_accum = 32`, or scaling LR accordingly).
- If the previous machine's NAS (`/mnt/xigmanas/work/tdt`) is mounted on the new machine, point `--data-dir /mnt/xigmanas/work/tdt/librispeech` and `--save-dir /mnt/xigmanas/work/tdt/checkpoints_ls100` to reuse the already-extracted dataset, manifests, and `spm_bpe_512.model`.
