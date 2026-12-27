# jax-tdt

Token-and-Duration Transducer (TDT) implemented in **Flax Linen** with **jaxtyping** static (`pyright`) and dynamic (`typeguard`) shape/dtype checking, protocol-based loosely coupled components, and a **pygrain** dataloader.

## Architecture & Abstractions

All pluggable components are defined via structural `@runtime_checkable` `Protocol`s in [`src/jax_tdt/protocols.py`](src/jax_tdt/protocols.py):

| Protocol | Default Implementation | Description |
| --- | --- | --- |
| `EncoderProtocol` | `TransformerEncoder` | 2-layer Conv2D 4× subsampling + Pre-LN Transformer blocks with RoPE |
| `PredictionNetworkProtocol` | `StatelessPredictionNetwork` | Embedding-only stateless predictor concatenating the last `context_size` token embeddings (`init_state` / `step` protocol also supports stateful RNN predictors) |
| `JoinerProtocol` | `TDTJoiner` | Projects encoder & predictor representations into independent token and duration logits |
| `TokenizerProtocol` | `CharTokenizer` | Character-level tokenizer (`blank=0`, space, `A-Z`) |
| `FeatureExtractorProtocol` | `LogMelFeatureExtractor` | 80-dim Log-Mel filterbank with per-utterance CMVN |
| `WaveformAugmentProtocol` | `SpeedPerturbAugment` | Anti-aliased polyphase speed perturbation (`0.9x`, `1.0x`, `1.1x`) |
| `FeatureAugmentProtocol` | `SpecAugment` | Pure-JAX frequency and time masking |
| `DataLoaderProtocol` | `GrainDataLoader` | `grain.python` (`pygrain`) dataloader with bucketed padding |

## TDT Loss & Decoding

- **Exact Forward-Backward TDT Loss** ([`src/jax_tdt/loss.py`](src/jax_tdt/loss.py)):
  - Implements Xu et al. (ICML 2023, *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations*).
  - Disallows blank transitions with duration $d = 0$, supports logit under-normalization ($\sigma$) and FastEmit ($\lambda$).
  - Uses `jax.lax.scan` over time with $O(\log U)$ `jax.lax.associative_scan` for $d = 0$ transitions and an exact closed-form `custom_vjp`.
- **TDT Decoding** ([`src/jax_tdt/decoding.py`](src/jax_tdt/decoding.py)):
  - **Time-synchronous TDT Beam Search** (`tdt_beam_search`): searches jointly over token and duration transitions with `logaddexp` prefix merging and lazy predictor state caching.
  - **Greedy TDT Decoding** (`tdt_greedy_decode`): frame-skipping greedy search with duration statistics.

## Verification

```bash
# Static type checking (jaxtyping + protocols)
pyright

# Unit tests (brute-force loss verification, finite-difference VJP check,
# protocol swapping, pygrain loader, beam search exact marginalization,
# runtime jaxtyping + typeguard shape/dtype enforcement)
pytest
```

## Training & Evaluation on CMU AN4

```bash
# Train tiny Transformer + stateless embedding-only TDT on AN4
python scripts/train.py --epochs 120 --batch-size 16 --sigma 0.02 --beam-size 8

# Evaluate a saved checkpoint with Greedy and Beam Search decoding
python scripts/eval.py --checkpoint checkpoints/best.msgpack --beam-size 8
```
