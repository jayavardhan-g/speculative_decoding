"""Thin helpers over HuggingFace's KV cache.

Speculative decoding needs two things a plain generate loop never does:
running a forward pass at an explicit absolute position range, and *rolling
back* the cache when drafted tokens are rejected.  Both are isolated here so
the decoding logic stays readable.
"""

from __future__ import annotations

import torch
from transformers import DynamicCache


def new_cache() -> DynamicCache:
    return DynamicCache()


def cache_length(cache: DynamicCache) -> int:
    """Number of leading positions this cache holds valid K/V for."""
    return int(cache.get_seq_length())


def crop_cache(cache: DynamicCache, length: int) -> None:
    """Discard K/V beyond ``length``. No-op if the cache is already shorter.

    This is the rollback used when drafted tokens are rejected: their K/V were
    computed for tokens that are not going to be part of the sequence, so they
    must not influence any later attention.
    """
    current = cache_length(cache)
    if current > length:
        # Passing the delta as a negative number means "remove this many
        # tokens", which is the only spelling accepted across both the
        # transformers 4.x and 5.x cache APIs.
        cache.crop(length - current)


@torch.inference_mode()
def forward_with_cache(
    model: torch.nn.Module,
    cache: DynamicCache,
    tokens: torch.Tensor,
    start_pos: int,
) -> torch.Tensor:
    """Run ``model`` over ``tokens`` placed at absolute positions
    ``[start_pos, start_pos + len(tokens))``, extending ``cache`` in place.

    ``tokens`` is 1-D (batch size 1 throughout Phase 0). Returns logits of
    shape ``(len(tokens), V)`` where row ``j`` predicts the token that follows
    absolute position ``start_pos + j``.
    """
    if tokens.dim() != 1:
        raise ValueError(f"expected 1-D tokens, got shape {tuple(tokens.shape)}")
    if cache_length(cache) != start_pos:
        raise ValueError(
            f"cache holds {cache_length(cache)} positions but forward starts at {start_pos}; "
            "cache and sequence have drifted out of sync"
        )

    n = tokens.numel()
    cache_position = torch.arange(start_pos, start_pos + n, device=tokens.device)
    out = model(
        input_ids=tokens.unsqueeze(0),
        past_key_values=cache,
        use_cache=True,
        cache_position=cache_position,
    )
    return out.logits[0]
