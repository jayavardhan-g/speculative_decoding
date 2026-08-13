"""Target-only autoregressive generation.

This is the correctness reference for the whole project: speculative decoding
must produce output drawn from exactly this distribution.  It deliberately
shares ``logits_to_probs`` with the speculative path so the two cannot drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .cache_utils import KVCache, cache_length, forward_with_cache, new_cache, reset_cache
from .models import LoadedModel
from .sampling import SamplingConfig, align_vocab, logits_to_probs, sample_from_probs


@dataclass
class GenerationResult:
    """Common return type for baseline and speculative generation."""

    tokens: list[int]  # newly generated tokens only, not the prompt
    n_target_forwards: int = 0
    n_draft_forwards: int = 0
    elapsed_s: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def n_generated(self) -> int:
        return len(self.tokens)

    @property
    def tokens_per_second(self) -> float:
        return self.n_generated / self.elapsed_s if self.elapsed_s > 0 else float("nan")


@torch.inference_mode()
def generate_baseline(
    target: LoadedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    cfg: SamplingConfig,
    eos_token_ids: set[int] | None = None,
    generator: torch.Generator | None = None,
    vocab_size: int | None = None,
    cache: KVCache | None = None,
) -> GenerationResult:
    """Plain one-token-at-a-time decoding from ``target``.

    Args:
        vocab_size: canonical vocabulary width. When comparing against
            speculative decoding this **must** be the decoder's
            ``vocab_size``, otherwise the two paths are sampling from
            distributions over different id spaces and any equality claim
            between them is vacuous. Defaults to the target's own width.
        cache: cache to decode into, emptied first. Pass the one the target's
            captured graphs were recorded against -- usually straight from a
            ``CachePool`` -- when comparing against a compiled speculative run.
            Defaults to a fresh ``DynamicCache``.
    """
    import time

    eos_token_ids = eos_token_ids or set()
    vocab_size = vocab_size or target.vocab_size
    device = prompt_ids.device
    if cache is None:
        cache = new_cache()
    else:
        reset_cache(cache)
    out_tokens: list[int] = []

    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()

    # Prefill.
    logits = forward_with_cache(target.model, cache, prompt_ids, 0)[-1]
    n_forwards = 1

    for _ in range(max_new_tokens):
        probs = logits_to_probs(align_vocab(logits, vocab_size), cfg)
        token = sample_from_probs(probs, generator)
        out_tokens.append(int(token))
        if int(token) in eos_token_ids:
            break
        logits = forward_with_cache(
            target.model, cache, token.view(1), cache_length(cache)
        )[-1]
        n_forwards += 1

    torch.cuda.synchronize() if device.type == "cuda" else None
    elapsed = time.perf_counter() - t0

    return GenerationResult(
        tokens=out_tokens,
        n_target_forwards=n_forwards,
        elapsed_s=elapsed,
    )
