"""Token-and-Duration Transducer (TDT) in Flax Linen with jaxtyping."""

from jax_tdt.bestrq import (
    BestRQConfig,
    BestRQModel,
    RandomProjectionQuantizer,
    apply_bestrq_mask,
    bestrq_loss,
)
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
    BeamOutput,
    DecodeResult,
    GreedyOutput,
    TDTDecodeFns,
    decode_dataset,
    make_decode_fns,
    make_jit_beam_decoder,
    make_jit_greedy_decoder,
    tdt_beam_search,
    tdt_greedy_decode,
)
from jax_tdt.encoder import (
    ConformerEncoder,
    ConformerEncoderLayer,
    ScannedBlockStack,
    SpeechEncoder,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from jax_tdt.layers import (
    ConformerConvModule,
    Conv2dSubsampling,
    FeedForward,
    MultiHeadSelfAttention,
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
from jax_tdt.optim import (
    OptimConfig,
    build_lr_schedule,
    build_optimizer,
    make_muon_dimension_numbers,
    make_weight_decay_mask,
    resolve_schedule_steps,
)
from jax_tdt.predictor import (
    ConcatPooler,
    LSTMPredictionNetwork,
    LocalTransformerPredictionNetwork,
    MultiHeadPosPooler,
    StatelessPredictionNetwork,
    V2EmbeddingPredictionNetwork,
    WindowedPredictionNetwork,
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
