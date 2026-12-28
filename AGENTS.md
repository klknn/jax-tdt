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
- `src/jax_tdt/encoder.py` — `Conv2DSubsampling` (supports `causal=True` left-only time padding `((2, 0), (1, 1))`), `build_attention_mask` (`causal`, `left_context`, `right_context`, `padding_mask`), `RoPEMultiHeadAttention`, `TransformerEncoder`.
- `src/jax_tdt/predictor.py` — `StatelessPredictionNetwork` (embedding-only, concatenates last `context_size` embeddings; also satisfies stateful `init_state`/`step` protocol).
- `src/jax_tdt/joiner.py` — `TDTJoiner` (outputs separate token and duration logits).
- `src/jax_tdt/model.py` — `TDTConfig`, `TDTModel`, `build_tdt_model`.
- `src/jax_tdt/decoding.py` — `tdt_greedy_decode`, `tdt_beam_search` (time-synchronous beam search with `logaddexp` prefix merging and predictor state caching), `decode_dataset`.
- `src/jax_tdt/features.py` — `LogMelFeatureExtractor` (80-dim Log-Mel + CMVN), `SpeedPerturbAugment`, `SpecAugment`.
- `src/jax_tdt/tokenizer.py` — `SentencePieceTokenizer` (`blank=0`, shifts SPM piece IDs by `+1`).
- `src/jax_tdt/data.py` — CMU AN4 dataset downloader, `CharTokenizer`, `GrainDataLoader`.
- `src/jax_tdt/librispeech.py` — LibriSpeech downloader, cached JSON manifest parser, lazy `GrainLibriSpeechDataLoader` with bucketed padding.
- `scripts/train.py` / `scripts/eval.py` — CMU AN4 training & evaluation scripts.
- `scripts/train_librispeech.py` — LibriSpeech + SentencePiece training & evaluation script (defaults to streaming causal + local attention).
- `tests/` — Unit tests for TDT loss (`test_tdt_loss.py`), model & streaming causality/locality (`test_model.py`), decoding (`test_decoding.py`), SentencePiece (`test_sentencepiece.py`), and CER/WER (`test_metrics.py`).

---

## 3. Current Progress & Handoff Status (as of 2026-12-28)

### Completed & Committed on `main`
1. **`f30abac`** — Core TDT implementation in Flax Linen + `jaxtyping` + `protocols.py` + `pygrain` + AN4 recipe.
   - Verified AN4 baseline (non-causal 6L Transformer + stateless predictor, char vocab 28, 50 epochs): val greedy **CER 3.04% / WER 4.77%** (checkpoint was trained locally; not tracked in git).
2. **`61a0c54`** — Added `SentencePieceTokenizer` and lazy `pygrain` LibriSpeech pipeline (`scripts/train_librispeech.py`, `src/jax_tdt/librispeech.py`).
3. **`0e56cd3`** — Added streaming **causal Conv2D subsampling** and **causal + local window attention** (`causal`, `left_context`, `right_context`) to `TransformerEncoder`, `TDTConfig`, `scripts/train.py`, and `scripts/train_librispeech.py`.
   - Verified `pyright` (0 errors) and `pytest` (including strict zero-future-leakage and bounded left-receptive-field tests).

### Interrupted / Next Task to Resume
- **LibriSpeech (`train-clean-100`) streaming TDT + SentencePiece training**:
  - On the previous machine, `dev-clean`, `test-clean`, and `train-clean-100` download/extraction and `spm_bpe_512.model` training completed, and the 7.07M-param streaming model (`causal=True, left_context=64, right_context=None`) initialized on GPU, **but the machine crashed right as training started** (before epoch 1 finished; no checkpoint was saved).
  - **Immediate goal on the new machine**:
    1. Set up the Python environment (see Section 4).
    2. Run the streaming LibriSpeech experiment with `scripts/train_librispeech.py` (see Section 5).
    3. Monitor training convergence (`dev_CER` / `dev_WER`, `frames/step`) and evaluate final `test-clean` Greedy + Beam Search WER/CER.
  - **Optional follow-ups**:
    - Update `scripts/eval.py` if standalone evaluation of `SentencePieceTokenizer` checkpoints is needed (currently `scripts/train_librispeech.py` runs final greedy + beam eval automatically at the end of training, while `scripts/eval.py` targets `CharTokenizer` AN4 checkpoints).
    - Add streaming chunk-by-chunk / KV-cache inference if real-time streaming decoding is requested later.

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
