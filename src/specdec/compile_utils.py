"""Capturing the decode step so it stops being launch-bound.

The measurement that motivates this module (``scripts/profile_overhead.py``):
at batch size 1 the forward-pass latency of every model in the pool came out at
``num_layers x 0.64 ms`` regardless of hidden size.  A 0.5B draft and a 7B
target cost nearly the same per call, because neither is doing enough
arithmetic to matter -- the wall clock is Python dispatch and kernel launch,
with the GPU idle between launches.  Speculative decoding needs
``draft_cost << target_cost``, so it cannot win until latency tracks FLOPs
again.

``torch.compile(mode="reduce-overhead")`` fixes this by fusing the per-layer
kernels and replaying the whole step as a single CUDA graph, which collapses
hundreds of launches into one.  Two conditions have to hold for the capture to
be legal, and both are why ``cache_utils`` looks the way it does:

* **Static addresses.**  Every tensor the graph touches must live at a fixed
  address across replays, so the K/V cache has to be a preallocated
  ``StaticCache`` reused across calls rather than a ``DynamicCache`` that
  reallocates each step.
* **Static shapes.**  A graph is captured per input length.  Decode lengths
  here are a small fixed set -- 1 for baseline and draft steps, 2 for the draft
  step that follows a fully-accepted iteration, ``gamma + 1`` for verification
  -- so we capture exactly those and leave prefill, whose length is whatever
  the prompt is, running eager.

Nothing here changes what is computed.  Correctness is unaffected in
principle, and ``tests/test_real_models.py`` checks it in practice by requiring
compiled speculative output to match uncompiled target-only output token for
token.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

# One entry per (model, input shape). The pool is four models with a handful of
# decode shapes each, plus recompiles for guard changes; the default of 8 is
# not enough and silently falls back to eager once exceeded.
_CACHE_SIZE_LIMIT = 64


def compile_decode(
    model: torch.nn.Module,
    shapes: Iterable[int],
    mode: str = "reduce-overhead",
    fullgraph: bool = True,
) -> None:
    """Attach a compiled fixed-shape decode step to ``model``, in place.

    ``forward_with_cache`` dispatches to it for exactly the input lengths in
    ``shapes`` and uses the eager forward for everything else.

    Args:
        shapes: input lengths to capture. Every decode length the model will
            actually see must be listed, or that step quietly runs eager and
            the speedup does not appear.
        mode: ``"reduce-overhead"`` adds CUDA graphs on top of inductor, which
            is where most of the win is here. ``"default"`` compiles without
            them, which is the useful comparison for attributing the gain --
            and the fallback if graph capture turns out to be unsafe.
        fullgraph: refuse to compile if the model graph-breaks. Worth keeping
            on: a graph break in the middle of the step puts the Python
            interpreter back on the critical path, which is the thing being
            removed.
    """
    shapes = frozenset(int(s) for s in shapes)
    if not shapes:
        raise ValueError("no decode shapes to capture")
    if any(s < 1 for s in shapes):
        raise ValueError(f"decode shapes must be >= 1, got {sorted(shapes)}")

    if getattr(model, "_specdec_decode_shapes", None) == shapes and (
        getattr(model, "_specdec_compile_mode", None) == mode
    ):
        # Several decoders share one target, and each of them asks for it to be
        # compiled. Rebuilding the wrapper would throw away work already done
        # and force a fresh capture on the next call.
        return

    torch._dynamo.config.cache_size_limit = max(
        torch._dynamo.config.cache_size_limit, _CACHE_SIZE_LIMIT
    )

    model._specdec_compiled_forward = torch.compile(
        model.forward, mode=mode, fullgraph=fullgraph, dynamic=False
    )
    model._specdec_decode_shapes = shapes
    model._specdec_compile_mode = mode


def is_compiled(model: torch.nn.Module) -> bool:
    return getattr(model, "_specdec_decode_shapes", None) is not None


def uncompile(model: torch.nn.Module) -> None:
    """Detach the compiled step, returning ``model`` to plain eager execution.

    Mostly for tests: compilation mutates the model in place, and a suite that
    shares one expensively-loaded pool between compiled and eager cases needs a
    way to hand it back unchanged.
    """
    for attr in ("_specdec_compiled_forward", "_specdec_decode_shapes", "_specdec_compile_mode"):
        if hasattr(model, attr):
            delattr(model, attr)


def warmup_decode(
    model: torch.nn.Module,
    cache_factory,
    shapes: Iterable[int],
    device: torch.device,
    prefix_len: int = 8,
) -> None:
    """Trigger compilation and graph capture ahead of any timed run.

    The first call at each shape pays compilation (tens of seconds for a 48
    layer model) and the next couple pay graph recording.  Doing that inside a
    benchmark is how you end up reporting the baseline at a third of its real
    throughput, so it is forced to happen here instead.

    ``cache_factory`` must hand back the *same* cache object the timed run will
    use -- a graph captured against one set of K/V addresses cannot be replayed
    against another.
    """
    from .cache_utils import forward_with_cache, reset_cache

    vocab = model.config.get_text_config().vocab_size
    for n in sorted(frozenset(int(s) for s in shapes)):
        # Three passes per shape: the first compiles, and cudagraph trees needs
        # a couple more before it is replaying rather than still recording.
        for _ in range(3):
            cache = cache_factory()  # acquiring from a pool already resets it
            forward_with_cache(model, cache, torch.randint(0, vocab, (prefix_len,), device=device), 0)
            forward_with_cache(model, cache, torch.randint(0, vocab, (n,), device=device), prefix_len)
            reset_cache(cache)
    torch.cuda.synchronize()
