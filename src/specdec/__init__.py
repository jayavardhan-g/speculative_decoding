"""Adaptive speculative decoding.

Phase 0: correct fixed-draft speculative decoding, plus the target-only
baseline it is verified against.
"""

from .baseline import GenerationResult, generate_baseline
from .models import LoadedModel, ModelSpec, load_model, load_registry, load_tokenizer
from .sampling import SamplingConfig, align_vocab, logits_to_probs, sample_from_probs
from .speculative import SpecStats, SpeculativeDecoder, verify_and_correct

__all__ = [
    "GenerationResult",
    "LoadedModel",
    "ModelSpec",
    "SamplingConfig",
    "SpecStats",
    "SpeculativeDecoder",
    "align_vocab",
    "generate_baseline",
    "load_model",
    "load_registry",
    "load_tokenizer",
    "logits_to_probs",
    "sample_from_probs",
    "verify_and_correct",
]
