"""Adaptive speculative decoding.

Phase 0: correct fixed-draft speculative decoding, plus the target-only
baseline it is verified against, plus the static-cache and CUDA-graph
machinery that makes a draft call meaningfully cheaper than a target call.
"""

from .baseline import GenerationResult, generate_baseline
from .cache_utils import CachePool, KVCache, crop_cache, forward_with_cache, new_cache
from .compile_utils import compile_decode, is_compiled, uncompile, warmup_decode
from .models import LoadedModel, ModelSpec, load_model, load_registry, load_tokenizer
from .sampling import SamplingConfig, align_vocab, logits_to_probs, sample_from_probs
from .speculative import SpecStats, SpeculativeDecoder, verify_and_correct

__all__ = [
    "CachePool",
    "GenerationResult",
    "KVCache",
    "LoadedModel",
    "ModelSpec",
    "SamplingConfig",
    "SpecStats",
    "SpeculativeDecoder",
    "align_vocab",
    "compile_decode",
    "crop_cache",
    "forward_with_cache",
    "generate_baseline",
    "is_compiled",
    "load_model",
    "load_registry",
    "load_tokenizer",
    "logits_to_probs",
    "new_cache",
    "sample_from_probs",
    "uncompile",
    "verify_and_correct",
    "warmup_decode",
]
