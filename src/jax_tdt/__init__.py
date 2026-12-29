"""Token-and-Duration Transducer (TDT) in Flax Linen with jaxtyping."""

from jax_tdt.checkpoint import (
    LoadedCheckpoint,
    load_checkpoint,
    load_train_state,
    save_checkpoint,
    save_train_state,
)
from jax_tdt.data import (
    Batch,
    CharTokenizer,
    GrainDataLoader,
    Utterance,
    UtteranceDataSource,
    load_an4_datasets,
)
from jax_tdt.decoding import (
    BeamHypothesis,
    DecodeResult,
    TDTDecodeFns,
    decode_dataset,
    make_decode_fns,
    tdt_beam_search,
    tdt_greedy_decode,
)
from jax_tdt.encoder import (
    ConformerConvModule,
    ConformerEncoder,
    ConformerEncoderLayer,
    Conv2dSubsampling,
    TransformerEncoder,
    build_attention_mask,
    subsampled_lengths,
)
from jax_tdt.features import (
    FeatureConfig,
    IdentityFeatureAugment,
    IdentityWaveformAugment,
    LogMelFeatureExtractor,
    SpecAugment,
    SpeedPerturbAugment,
    extract_log_mel_fbank,
    spec_augment,
    speed_perturb,
)
from jax_tdt.joiner import TDTJoiner
from jax_tdt.librispeech import (
    GrainLibriSpeechDataLoader,
    LibriSpeechDataSource,
    LibriSpeechRecord,
    download_librispeech_split,
    parse_librispeech_split,
)
from jax_tdt.loss import hat_token_log_probs, tdt_loss
from jax_tdt.metrics import ErrorRateResult, compute_cer, compute_wer
from jax_tdt.model import TDTConfig, TDTModel, build_tdt_model
from jax_tdt.predictor import (
    LSTMPredictionNetwork,
    LocalTransformerPredictionNetwork,
    StatelessPredictionNetwork,
    V2EmbeddingPredictionNetwork,
)
from jax_tdt.protocols import (
    DataLoaderProtocol,
    EncoderProtocol,
    FeatureAugmentProtocol,
    FeatureExtractorProtocol,
    JoinerProtocol,
    PredictionNetworkProtocol,
    TokenizerProtocol,
    WaveformAugmentProtocol,
)
from jax_tdt.rope import apply_rope
from jax_tdt.tensorboard import TensorBoardLogger
from jax_tdt.tokenizer import SentencePieceTokenizer

__all__ = [
    "Batch",
    "BeamHypothesis",
    "CharTokenizer",
    "ConformerConvModule",
    "ConformerEncoder",
    "ConformerEncoderLayer",
    "Conv2dSubsampling",
    "DataLoaderProtocol",
    "DecodeResult",
    "EncoderProtocol",
    "ErrorRateResult",
    "FeatureAugmentProtocol",
    "FeatureConfig",
    "FeatureExtractorProtocol",
    "GrainDataLoader",
    "GrainLibriSpeechDataLoader",
    "IdentityFeatureAugment",
    "IdentityWaveformAugment",
    "JoinerProtocol",
    "LSTMPredictionNetwork",
    "LibriSpeechDataSource",
    "LibriSpeechRecord",
    "LoadedCheckpoint",
    "LocalTransformerPredictionNetwork",
    "LogMelFeatureExtractor",
    "PredictionNetworkProtocol",
    "SentencePieceTokenizer",
    "SpecAugment",
    "SpeedPerturbAugment",
    "StatelessPredictionNetwork",
    "TDTConfig",
    "TDTDecodeFns",
    "TDTJoiner",
    "TDTModel",
    "TensorBoardLogger",
    "TokenizerProtocol",
    "TransformerEncoder",
    "Utterance",
    "UtteranceDataSource",
    "V2EmbeddingPredictionNetwork",
    "WaveformAugmentProtocol",
    "apply_rope",
    "build_attention_mask",
    "build_tdt_model",
    "compute_cer",
    "compute_wer",
    "decode_dataset",
    "download_librispeech_split",
    "extract_log_mel_fbank",
    "hat_token_log_probs",
    "load_an4_datasets",
    "load_checkpoint",
    "load_train_state",
    "make_decode_fns",
    "parse_librispeech_split",
    "save_checkpoint",
    "save_train_state",
    "spec_augment",
    "speed_perturb",
    "subsampled_lengths",
    "tdt_beam_search",
    "tdt_greedy_decode",
    "tdt_loss",
]
