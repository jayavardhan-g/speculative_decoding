"""KV cache handling: positioned forward passes, and rollback after rejection.

Speculative decoding needs two things a plain generate loop never does: running
a forward pass at an explicit absolute position range, and *rolling back* the
cache when drafted tokens are rejected.  Both are isolated here so the decoding
logic stays readable.

Two backends
------------
``DynamicCache`` grows by ``torch.cat`` on every step.  That is fine for
correctness and it is what the tiny-model tests use, but it reallocates the K/V
tensors each step, so their addresses change and CUDA graphs cannot be replayed
over them.

``StaticCache`` preallocates the full ``max_cache_len`` up front and mutates it
in place at a device-resident write offset.  That makes it capturable, and it
also makes rollback *free*: rejected proposals are undone by moving the write
offset back, with no data movement at all.  The stale K/V left above the offset
is overwritten by the next forward, and anything beyond that is masked out by
causality -- a query at absolute position ``t`` can only attend to keys at
positions ``<= t``.  See :func:`crop_cache`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import DynamicCache, StaticCache
from transformers.cache_utils import Cache


@dataclass
class KVCache:
    """A HuggingFace cache plus the sequence length we consider valid.

    The length is tracked here, host-side, rather than read back from the
    backend.  Both backends know it, but on the static backend it lives in a
    GPU tensor and reading it costs a device-to-host sync -- and a sync per
    decode step is exactly the overhead this project exists to remove.
    """

    backend: Cache
    length: int = 0
    static: bool = False
    max_length: int | None = None  # preallocated capacity; None means unbounded


def new_cache(model: torch.nn.Module | None = None, max_length: int | None = None) -> KVCache:
    """Allocate a cache.

    With ``max_length`` unset this is a plain ``DynamicCache``.  Passing
    ``max_length`` (and the model whose config describes the layer layout)
    preallocates a ``StaticCache`` instead, which is the form CUDA graphs
    require.
    """
    if max_length is None:
        return KVCache(backend=DynamicCache(), length=0, static=False)
    if model is None:
        raise ValueError("a static cache needs the model whose config it is sized from")
    backend = StaticCache(config=model.config, max_cache_len=max_length)
    return KVCache(backend=backend, length=0, static=True, max_length=max_length)


def cache_length(cache: KVCache) -> int:
    """Number of leading positions this cache holds valid K/V for."""
    return cache.length


class CachePool:
    """One reusable KV cache per model.

    Batch size is 1 and only one sequence is ever in flight, so a single cache
    per model is enough.  Once decode steps are captured as CUDA graphs it also
    becomes *required*: a graph is bound to the K/V addresses it recorded
    against, so handing each decoder its own cache would force a re-capture
    every time the runtime switched drafts.  That would be draft-switching
    overhead this project manufactured rather than measured -- exactly the
    failure mode the brief warns about -- so the pool makes the sharing
    structural.
    """

    def __init__(self, max_length: int | None = None) -> None:
        self.max_length = max_length
        self._caches: dict[tuple[int, str], KVCache] = {}

    def acquire(self, model: torch.nn.Module, role: str = "target") -> KVCache:
        """Return this model's cache for ``role``, emptied for a new sequence.

        Keyed by role as well as model because one module can legitimately play
        both parts -- a model drafting for itself is the degenerate case the
        correctness tests use, and it needs two independent caches even though
        there is only one set of weights.
        """
        key = (id(model), role)
        cache = self._caches.get(key)
        if cache is None:
            cache = new_cache(model, self.max_length)
            self._caches[key] = cache
        else:
            reset_cache(cache)
        return cache


def reset_cache(cache: KVCache) -> None:
    """Return the cache to empty so it can be reused for another sequence.

    Reuse matters for the static backend: a fresh allocation would move the K/V
    tensors, and a captured CUDA graph is bound to the addresses it was
    recorded against.
    """
    if cache.static:
        _rewind_static(cache.backend, 0)
    else:
        cache.backend = DynamicCache()
    cache.length = 0


def cache_capacity(cache: KVCache) -> int | None:
    """Preallocated capacity, or ``None`` for the growable backend."""
    return cache.max_length


def crop_cache(cache: KVCache, length: int) -> None:
    """Discard K/V beyond ``length``. No-op if the cache is already shorter.

    This is the rollback used when drafted tokens are rejected: their K/V were
    computed for tokens that are not going to be part of the sequence, so they
    must not influence any later attention.

    On the static backend nothing is erased -- the write offset simply moves
    back, and the stale entries above it are harmless.  Positions the next
    forward writes to are overwritten before attention reads them, and
    positions above *that* are excluded by the causal mask, which only lets a
    query at absolute position ``t`` see keys at positions ``<= t``.
    """
    if length >= cache.length:
        return
    if cache.static:
        _rewind_static(cache.backend, length)
    else:
        # Passing the delta as a negative number means "remove this many
        # tokens", which is the only spelling accepted across both the
        # transformers 4.x and 5.x cache APIs.
        cache.backend.crop(length - cache.length)
    cache.length = length


@torch.inference_mode()
def _rewind_static(backend: Cache, length: int) -> None:
    """Move a StaticCache's write offset to ``length``.

    ``StaticLayer.update`` ignores the ``cache_position`` it is handed and
    writes at its own ``cumulative_length`` counter, so that counter *is* the
    cache length.  It is filled in place because it carries a
    ``mark_static_address`` tag: rebinding it would invalidate every CUDA graph
    captured against this cache.

    ``inference_mode`` is required, not incidental. The counter is allocated
    during the first forward, which runs under inference mode, so it is an
    inference tensor and torch refuses to mutate it from outside.
    """
    for layer in backend.layers:
        counter = getattr(layer, "cumulative_length", None)
        if counter is not None:
            counter.fill_(length)


@torch.inference_mode()
def forward_with_cache(
    model: torch.nn.Module,
    cache: KVCache,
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
    if cache.length != start_pos:
        raise ValueError(
            f"cache holds {cache.length} positions but forward starts at {start_pos}; "
            "cache and sequence have drifted out of sync"
        )

    n = tokens.numel()
    if cache.max_length is not None and start_pos + n > cache.max_length:
        raise ValueError(
            f"static cache holds {cache.max_length} positions but the sequence "
            f"needs {start_pos + n}; raise max_length"
        )

    cache_position = torch.arange(start_pos, start_pos + n, device=tokens.device)
    forward, captured = _select_forward(model, n)
    out = forward(
        input_ids=tokens.unsqueeze(0),
        past_key_values=cache.backend,
        use_cache=True,
        cache_position=cache_position,
    )
    cache.length = start_pos + n

    logits = out.logits[0]
    # A CUDA-graph replay hands back a view into graph-owned memory, which the
    # next replay overwrites. The draft phase holds gamma of these at once, so
    # they have to be copied out.
    return logits.clone() if captured else logits


def _select_forward(model: torch.nn.Module, n_tokens: int):
    """Pick the compiled fixed-shape step if one was captured for this length.

    Returns ``(callable, is_captured)``.  Anything without a captured shape --
    prefill above all, whose length varies per prompt -- falls through to the
    eager forward, which is what we want: compiling it would recompile on every
    new prompt length for no benefit.
    """
    shapes = getattr(model, "_specdec_decode_shapes", None)
    if shapes is not None and n_tokens in shapes:
        return model._specdec_compiled_forward, True
    return model.forward, False
