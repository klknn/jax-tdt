# AGENTS.md — jax-tdt Handoff & Development Guide

This repository implements **Token-and-Duration Transducer (TDT)** (Xu et al., ICML 2023) in **Flax Linen** with **jaxtyping** static (`pyright`) and dynamic (`typeguard`) shape/dtype checking.

---

## 1. Hard Constraints & Coding Conventions

- **No `beartype`**: Use `jaxtyping` + `typeguard==2.13.3` via direct imports (`from jaxtyping import ...`, `from typeguard import typechecked`, `@jaxtyped(typechecker=typechecked)`). Do **not** introduce `beartype` or a wrapper `types.py` module.
- **No `__all__` or banner comments**: Do **not** use `__all__` in modules (prefix non-public helpers/classes with `_`), and do **not** add dashed `# ---` section separator comments.
- **Google Python Style & Lingvo-style Python configs**: Follow Google Python Style enforced via `ruff` (`line-length = 80`, `snake_case` functions including `build_*` factories, `DTypeLike` instead of `Any`, plain Google-style docstrings without Sphinx RST markup, minimal `__init__.py` files). **Module-only imports (§2.2)**: import packages and modules only (`from jax_tdt import encoder`, `import dataclasses`, `import pathlib`, `import typeguard`), never individual classes or functions (exceptions limited to `__future__`, `typing`, `collections.abc`, and `jaxtyping` type-annotation symbols). Name `Protocol` interfaces directly (`Encoder`, `PredictionNetwork`, `Joiner`, `Tokenizer`, `FeatureExtractor`, `WaveformAugment`, `FeatureAugment`, `DataLoader`) without a `*Protocol` suffix. Configure experiments via standalone `.py` snippets in `configs/` defining `get_config()` (no flag walls, no flat `TDTConfig`, no JSON config serialization); dump inference graphs as self-contained StableHLO SavedModels via `jax.export`.
- **Protocol-based loose coupling**: Keep encoder, prediction network, joiner, tokenizer, feature extractor, waveform/feature augmentations, and dataloaders decoupled via `@runtime_checkable` `Protocol`s in `src/jax_tdt/protocols.py`.
- **Dataloading**: Use `grain.python` (`pygrain`) for dataloaders (`GrainDataLoader` for AN4, `GrainLibriSpeechDataLoader` for lazy LibriSpeech loading).
- **Lint, type & test checks**: Always keep `ruff check`, `ruff format --check`, `pyright` (`0 errors, 0 warnings`), and `pytest` passing before committing.

---

## 2. Repository Map

- `src/jax_tdt/protocols.py` — Structural `Protocol` definitions (`Encoder`, `PredictionNetwork`, `Joiner`, `Tokenizer`, `FeatureExtractor`, `WaveformAugment`, `FeatureAugment`, `DataLoader`).
- `src/jax_tdt/loss.py` — Exact Forward-Backward TDT loss (`jax.lax.scan` + $O(\log U)$ `associative_scan` for $d=0$ transitions, closed-form `custom_vjp`, $\sigma$ logit under-normalization, FastEmit $\lambda$, and optional Hybrid Autoregressive Transducer `hat=True` factorization via `hat_token_log_probs`).
- `src/jax_tdt/rope.py` — `apply_rope` (`float32` Rotary Position Embeddings with optional explicit positions).
- `src/jax_tdt/layers.py` — Reusable Pre-LN building blocks (`Conv2dSubsampling`, `FeedForward`, `MultiHeadSelfAttention`, `ConformerConvModule`) and `subsampled_lengths` / `build_attention_mask` / `mask_padded`.
- `src/jax_tdt/encoder.py` — Pure-composition `SpeechEncoder(frontend, blocks)`, `ScannedBlockStack` (`nn.remat_scan` for constant compile time & $O(1)$ depth activation memory), `TransformerEncoderLayer`, `ConformerEncoderLayer`, and `build_transformer_encoder` / `build_conformer_encoder` builders (all supporting `bfloat16` compute with `float32` params/softmax/RoPE).
- `src/jax_tdt/predictor.py` — Pure-composition `WindowedPredictionNetwork(pooler)` (`ConcatPooler` via `build_stateless_predictor`, `MultiHeadPosPooler` via `build_v2_embed_predictor` for Google Botros et al. 2021), `LSTMPredictionNetwork`, and `LocalTransformerPredictionNetwork` (causal local-window Transformer with fixed-size $O(L)$ KV cache).
- `src/jax_tdt/joiner.py` — `TDTJoiner` (outputs separate token and duration logits).
- `src/jax_tdt/model.py` — Minimal `TDTModel(encoder, predictor, joiner)` container (composed directly in Python configs).
- `src/jax_tdt/config.py` — Lingvo-style Python config dataclasses (`TDTExperiment`, `BestRQExperiment`) and path-based `load_config()`.
- `src/jax_tdt/export.py` — Dynamic-shape `(batch, time, feat)` StableHLO SavedModel export (`export_stablehlo`) and standalone inference loader (`load_stablehlo` / `StableHLOASR`) via `jax.export`.
- `src/jax_tdt/optim.py` — Portable step-based LR schedules (`cosine`, `wsd`, `inv_sqrt`) and optimizers (`adamw`, `rmspropw` [pure & LaPropW], `muon` with hidden-2D routing + `consistent_rms=0.2`, `ademamix`, `lion`) with 2D-only weight decay masking.
- `src/jax_tdt/bestrq.py` — Lingvo/Praxis-style BEST-RQ self-supervised pretraining (`RandomProjectionQuantizer`, `apply_bestrq_mask`, `BestRQModel`, `bestrq_loss`, causal & bidirectional frame-stacking alignment).
- `src/jax_tdt/train_utils.py` — Shared runner helpers (`count_parameters`, `configure_jax`, `update_ema`, `load_librispeech_splits`).
- `src/jax_tdt/decoding/` — Modular decoding subpackage: `step.py` (`TDTDecodeFns`, `make_decode_fns`), `greedy.py` (`GreedyOutput`, `make_jit_greedy_decoder` via `jax.lax.while_loop`), `beam.py` (`BeamOutput`, `make_jit_beam_decoder` via `jax.lax.scan` + ring buffer + 64-bit rolling-hash prefix merging), `reference.py` (`tdt_greedy_decode`, `tdt_beam_search`), and `dataset.py` (`decode_dataset`).
- `src/jax_tdt/features.py` — `LogMelFeatureExtractor` (80-dim Log-Mel + CMVN), `SpeedPerturbAugment`, `SpecAugment`.
- `src/jax_tdt/tokenizer.py` — `SentencePieceTokenizer` (`blank=0`, shifts SPM piece IDs by `+1`).
- `src/jax_tdt/data.py` — CMU AN4 dataset downloader, `CharTokenizer`, `GrainDataLoader`.
- `src/jax_tdt/librispeech.py` — LibriSpeech downloader, cached JSON manifest parser, lazy `GrainLibriSpeechDataLoader` with jittered length-bucketed padding (`bucket_sort=True`).
- `src/jax_tdt/checkpoint.py` — Pure `.msgpack` atomic weight (`save_params`/`load_params`) and resumable training-state (`save_train_state`/`load_train_state`) serialization (zero JSON config files).
- `src/jax_tdt/tensorboard.py` — Lightweight `TensorBoardLogger` wrapper (`tensorboardX`).
- `configs/` — Standalone Lingvo-style Python experiment configs (`an4.py`, `ls100_streaming.py`, `ls960_streaming.py`, `bestrq_ls960.py`, `librilight_1h_ft.py`).
- `scripts/train.py` — Unified trainer for any `TDTExperiment` or `BestRQExperiment` config (`python scripts/train.py configs/ls960_streaming.py [--resume]`), auto-exporting StableHLO SavedModels.
- `scripts/export.py` — Standalone `.msgpack` + Python config → StableHLO SavedModel exporter.
- `scripts/eval.py` — Evaluates StableHLO SavedModels (zero model code/JSON) or `(config.py, .msgpack)` checkpoints on LibriSpeech or AN4.
- `tests/` — Unit tests for TDT loss (`test_tdt_loss.py`), model & streaming causality/locality (`test_model.py`), decoding (`test_decoding.py`), SentencePiece & LibriSpeech loader (`test_sentencepiece.py`), checkpoint/resume (`test_checkpoint.py`), and CER/WER (`test_metrics.py`).

---

## 3. Current Progress & Handoff Status (as of 2026-12-29)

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
7. **Lightweight Streaming, Fast Pipeline, HAT-TDT, and V2 Embedding Predictor (`8c9d02d`, `b5fe1e1`)**:
   - Eliminated CPU/IPC dataloader bottleneck (`_ExtractedLibriSpeechSource` with `worker_count=0, read_threads=8, OPENBLAS_NUM_THREADS=1`: **550–598 utts/s**, `data_wait = 0.5%`), tightened length bucketing to 4×3 `(768, 1280, 1600, 1920) × (80, 112, 144)`, deferred per-step device-to-host metric syncs, and added fused `single_train_step` for `grad_accum=1` — raising RTX 3070 Laptop steady-state GPU utilization from ~20% to **93–98%** (~74W, 6.2 GiB VRAM).
   - Added `--no-rope` (NoPE), `--hat` (Hybrid Autoregressive Transducer factorization with exact closed-form VJP), `--predictor-type local_transformer`, and `--predictor-type v2_embed` (Botros et al. 2021). Verified `pyright` (0 errors, 0 warnings) and `pytest` (**47/47 passed**).
   - **Matched 16-epoch lightweight streaming NoPE pilots (`train-clean-100`, 8L causal Conformer `d=192, k=9, 8x, bf16, left_context=32`):**
     - **Pilot A — 1L LSTM + Std TDT** (7.68M, 460K pred, `3.15 min/ep`): `dev-clean` (200) `11.97% / 26.49%`, `dev-other` (200) `24.28% / 45.15%`, `test-clean` (200) Greedy `8.27% / 20.13%`, Beam-8 `6.94% / 17.50%` (`RTF=0.1326`).
     - **Pilot C — 1L LSTM + HAT-TDT** (7.68M, 460K pred, `3.18 min/ep`): `dev-clean` (200) `12.57% / 27.89%`, `dev-other` (200) `24.65% / 45.75%`, `test-clean` (200) Greedy `8.40% / 20.22%`, Beam-8 **`6.98% / 17.29%`** (`RTF=0.1302`). Full 4-split Greedy: `dev-clean` `10.75% / 24.09%`, `test-clean` `11.00% / 24.71%`, `dev-other` `24.91% / 46.17%`, `test-other` `25.43% / 47.35%` (`RTF=0.010–0.014`).
     - **Pilot D — V2 Multi-Head Embed (`N=2, H=4`) + HAT-TDT** (7.32M, **99K pred**, `2.81 min/ep`): `dev-clean` (200) `13.03% / 28.66%`, `dev-other` (200) `24.77% / 46.41%`, `test-clean` (200) Greedy `10.07% / 23.97%`, Beam-8 `8.04% / 20.09%` (`RTF=0.1189`).
     - **Pilot B — 1L Local-Attn Transformer (`L=8, NoPE`) + Std TDT** (7.85M, 626K pred, `2.77 min/ep`): `dev-clean` (200) `16.11% / 35.28%`, `test-clean` (200) Greedy `12.42% / 29.41%`, Beam-8 `10.36% / 24.92%` (1-layer NoPE attention lacks positional cues and behaves as a bag-of-tokens).
     - **Pilot E — 8L Transformer `d=256` + Stateless (`8x, NoPE`) + HAT-TDT** (6.95M, 65K pred, `2.78 min/ep`): `dev-clean` (200) `15.48% / 35.23%`, `dev-other` (200) `27.54% / 50.76%`, `test-clean` (200) Greedy `12.52% / 29.87%`, Beam-8 `9.78% / 24.28%` (`RTF=0.1103`).
     - **Pilot F — 8L Transformer `d=256` + Stateless (`8x, RoPE`) + HAT-TDT** (6.95M, 65K pred, `2.87 min/ep`): `dev-clean` (200) `13.34% / 29.87%`, `dev-other` (200) `23.98% / 46.29%`, `test-clean` (200) Greedy `9.52% / 23.93%` (`RTF=0.0110`), Beam-8 `7.89% / 20.41%` (`RTF=0.1107`) — confirming RoPE recovers **−5.9% WER** over NoPE inside local-window Transformer.
     - **Pilot H — 8L Conformer `d=192` + Stateless (`8x, NoPE`) + HAT-TDT** (7.29M, 65K pred, `2.88 min/ep`): `dev-clean` (200) `12.35% / 28.39%`, `dev-other` (200) `23.72% / 45.59%`, `test-clean` (200) Greedy `8.85% / 22.29%` (`RTF=0.0130`), Beam-8 `7.46% / 19.27%` (`RTF=0.1150`).
     - **Pilot H-RoPE — 8L Conformer `d=192` + Stateless (`8x, fp32-RoPE`) + HAT-TDT** (7.29M, 65K pred, `2.88 min/ep`): `dev-clean` (200) **`11.91% / 28.22%`**, `dev-other` (200) **`23.69%`** `/ 46.10%`, `test-clean` (200) Greedy **`8.65% / 22.03%`** (`RTF=0.0141`), Beam-8 **`7.26% / 19.18%`** (`RTF=0.1147`) — best overall lightweight balance of WER, Beam-8 RTF, external LM friendliness (HAT + 2-gram stateless), and longform stability (`left_context=32` bounded RoPE).
8. **Pure-Composition Refactor (`646de01`) & Full 960h LibriSpeech Run**:
   - Refactored `rope.py`, `layers.py`, `encoder.py`, `predictor.py`, `model.py`, `decoding.py`, and `scripts/train_librispeech.py` to clean pure composition (zero inheritance, stripped redundant `TDTModel` forwarding methods, added `scripts/migrate_checkpoint.py`). Verified `pyright` (0 errors) and `pytest` (47/47 passed).
   - **Completed 960h run (`checkpoints/ls960_lite_conf_stateless_rope_hat/`, backed up to `/mnt/xigmanas/work/tdt/checkpoints_ls960_lite_conf_stateless_rope_hat/`):** Winning **Pilot H-RoPE** (`7.29M`, `8L Causal Conformer d=192, k=9, 8x, left_context=32, fp32-RoPE, Stateless N=2 (65K pred), HAT-TDT, bf16, b16x2`), 15 epochs on 948.7h (`train-clean-100 + train-clean-360 + train-other-500`, `8h 32m`, best ckpt at Ep 13 / `upd 111,000`). Full 4-split evaluation (11,126 utts, 21.2h audio; evaluated in **5m 30s total** via compiled `while_loop`/`scan` GPU decoders):
     - Full `dev-clean` (2,703 utts): Greedy **CER 4.52% / WER 11.65%** (`frames/step=1.68`), Beam-8 **CER 4.07% / WER 10.70%**
     - Full `test-clean` (2,620 utts): Greedy **CER 4.55% / WER 11.80%** (`RTF=0.00066`, **25× faster** than Python loop), Beam-8 **CER 4.08% / WER 10.77%** (`RTF=0.00185`, **56× faster** than Python loop)
     - Full `dev-other` (2,864 utts): Greedy **CER 11.85% / WER 24.92%** (`RTF=0.00069`), Beam-8 **CER 10.86% / WER 22.92%** (`RTF=0.00192`)
     - Full `test-other` (2,939 utts): Greedy **CER 11.81% / WER 25.29%** (`RTF=0.00066`), Beam-8 **CER 10.88% / WER 23.46%** (`RTF=0.00188`)
   - Earlier paused 960h runs (legacy layout, migratable via `scripts/migrate_checkpoint.py`): `checkpoints/ls960_streaming/` and `checkpoints/ls960_conformer_lstm_8x/`.
9. **Step-Based Optimizer Sweep (`1294533`) & BEST-RQ 960h Pretraining → LibriLight `1h` (`f46d1a7`, `d4ec706`)**:
   - Added portable step-based schedules (`--max-updates`, `--warmup-steps`, `--decay-steps`, `--lr-schedule wsd|cosine|inv_sqrt`) and optimizers (`adamw`, `rmspropw`, `muon`, `ademamix`, `lion`) in `src/jax_tdt/optim.py`. Verified `pyright` (0 errors) and `pytest` (**80/80 passed**).
   - **Matched 7,000-step optimizer sweep (`train-clean-100`, Pilot H-RoPE 7.29M, `warmup=1500, decay=1500, wd_mask_2d`):**
     - **Winner — `Muon (lr=3e-3, rms=0.2) + WSD`**: `dev-clean` (200) **12.44% / 27.43%**, `dev-other` (200) **22.93% / 43.78%**, `test-clean` (200) Greedy **22.03%** / Beam-8 **19.27%** — beat the entire **14,112-step (16-epoch)** `AdamW + cosine` baseline in **half the steps (>2× step efficiency, ~1.8× wall-clock speedup)**.
     - `AdamW (lr=2e-3) + WSD`: `dev-clean` 14.22% / 31.85%, `dev-other` 27.03% / 50.67%, `test-clean` Beam-8 22.87%.
     - `RMSPropW + mom=0.9 (LaPropW, lr=2e-3) + WSD`: `dev-clean` 14.89% / 32.70%, `dev-other` 26.28% / 49.59%, `test-clean` Beam-8 24.21%.
     - `Pure RMSPropW (mom=0.0, lr=6e-4) + WSD`: `dev-clean` 19.48% / 41.88%, `dev-other` 32.42% / 58.63%, `test-clean` Beam-8 32.07% (momentum is essential for fast escape & convergence on noisy batch-32 latent-alignment TDT; warmup ramp slope must stay $\le 1.33\times 10^{-6}\text{/step}$ to avoid early Conformer blank collapse).
   - **BEST-RQ 960h pretraining (`Muon + WSD`, `25,000` steps ≈ 72 min, `4×4096` frozen codebooks, `400ms` spans, `6.97M` encoder, backed up to `/mnt/xigmanas/work/tdt/bestrq_ls960_*`):**
     - Causal BEST-RQ (`bestrq_ls960_causal_muon`): `loss 8.32 → 5.65`, masked top-1 acc `9.52%`.
     - Bidirectional BEST-RQ (`bestrq_ls960_bidir_muon`): `loss 8.32 → 5.29`, masked top-1 acc `11.75%`.
   - **LibriLight `1h` (`286` utts, `62.4 min`) fine-tuning (`2,500` steps, `Muon + WSD`, zero external LM):**
     - From-Scratch (`BPE-256`): `dev-clean` 78.00% / 107.12%, `dev-other` 74.89% / 101.52%, `test-clean` Beam-8 92.60% / 99.83%.
     - Causal BEST-RQ → Causal FT (`BPE-256`): `dev-clean` 64.23% / 95.77%, `dev-other` 67.76% / 97.75%, `test-clean` Beam-8 57.54% / 88.78%.
     - Bidir BEST-RQ → Causal FT (`BPE-256`): `dev-clean` 71.43% / 102.39%, `dev-other` 71.21% / 99.24% (causal conv padding mismatch hurts direct bidir→causal transfer on 1h).
     - Bidir BEST-RQ → Bidir FT (`BPE-256`): `dev-clean` 53.09% / 85.57%, `dev-other` 58.42% / 89.59%, `test-clean` Beam-8 44.02% / 75.77%.
     - **Bidir BEST-RQ → Bidir FT (`BPE-64`)**: `dev-clean` **43.46% / 80.13%**, `dev-other` **51.00% / 85.41%**, `test-clean` Greedy **41.01% / 79.09%**, Beam-8 **36.53% / 72.62%** (**−34.5% `dev-clean` CER / −56.1% `test-clean` Beam-8 CER vs from-scratch**).

---

## 4. Environment Setup & Verification

```bash
# Create virtual environment (Python 3.11 or 3.12)
python3 -m venv .venv
source .venv/bin/activate

# Install with CUDA 12 GPU support + dev tools (omit cuda12 for CPU-only)
pip install -U pip
pip install -e ".[cuda12,dev]"

# Lint & format check (Google Python Style via ruff)
ruff check src configs scripts tests && ruff format --check src configs scripts tests

# Static type check
pyright

# Unit tests (CPU is fast and avoids GPU memory contention)
JAX_PLATFORMS=cpu pytest
```

---

## 5. Running Experiments & StableHLO Export

Edit or copy any Python config in `configs/` (defining `get_config()`) and run:

```bash
# Train TDT or BEST-RQ from a standalone Python config
python scripts/train.py configs/ls100_streaming.py [--resume]

# Export a trained .msgpack checkpoint + config to a self-contained StableHLO SavedModel
python scripts/export.py configs/ls100_streaming.py \
  --ckpt checkpoints/ls100_streaming/best.msgpack \
  --out checkpoints/ls100_streaming/saved_model

# Evaluate a StableHLO SavedModel directly (no Python config or Flax model code needed)
python scripts/eval.py \
  --saved-model checkpoints/ls100_streaming/saved_model \
  --data-dir /mnt/xigmanas/work/tdt/librispeech \
  --splits dev-clean test-clean \
  --mode both
```
