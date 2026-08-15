"""The static KV cache backend must be indistinguishable from the dynamic one.

Switching to ``StaticCache`` is a performance change -- it is what lets the
decode step be captured as a CUDA graph -- but it moves rollback from "delete
the rejected K/V" to "move the write offset back and leave the rejected K/V
lying there". That is only sound because the stale entries are either
overwritten by the next forward or excluded by causal masking, and "only sound
because" is exactly the kind of claim that deserves a test rather than a
comment.

If the masking argument were wrong, rejected proposals would leak into later
attention: the text would still look fine, and the output distribution would
quietly stop matching the target's. So these tests compare against the dynamic
backend token for token, and lean on cases with *many* rejections, since a run
that accepts everything never exercises rollback at all.
"""

from __future__ import annotations

import pytest
import torch

from specdec.baseline import generate_baseline
from specdec.cache_utils import (
    CachePool,
    cache_length,
    crop_cache,
    forward_with_cache,
    new_cache,
)
from specdec.controller import DepthController
from specdec.sampling import SamplingConfig
from specdec.speculative import SpeculativeDecoder

GAMMAS = [1, 2, 3, 5]
MAX_CACHE_LEN = 128


@pytest.fixture
def static_pool() -> CachePool:
    return CachePool(max_length=MAX_CACHE_LEN)


# --------------------------------------------------------------------------
# The cache primitive on its own.
# --------------------------------------------------------------------------


def test_rollback_then_rewrite_matches_never_having_written(tiny_target, tiny_prompt):
    """Write, roll back, write something else: the result must not remember.

    This is the rollback contract in its sharpest form. The static backend does
    not erase the discarded K/V, so if causal masking did not exclude it, the
    logits here would differ.
    """
    device = tiny_prompt.device
    wrong = torch.tensor([5, 5, 5], dtype=torch.long, device=device)
    right = torch.tensor([1, 4], dtype=torch.long, device=device)
    n = int(tiny_prompt.numel())

    def run(cache, poison: bool) -> torch.Tensor:
        forward_with_cache(tiny_target.model, cache, tiny_prompt, 0)
        if poison:
            forward_with_cache(tiny_target.model, cache, wrong, n)
            crop_cache(cache, n)
            assert cache_length(cache) == n
        return forward_with_cache(tiny_target.model, cache, right, n)

    for max_length in (None, MAX_CACHE_LEN):
        clean = run(new_cache(tiny_target.model, max_length), poison=False)
        rolled = run(new_cache(tiny_target.model, max_length), poison=True)
        torch.testing.assert_close(clean, rolled)


def test_static_and_dynamic_forwards_agree(tiny_target, tiny_prompt):
    """Same tokens, same positions, both backends -- same logits."""
    dynamic = new_cache()
    static = new_cache(tiny_target.model, MAX_CACHE_LEN)
    assert static.static and not dynamic.static

    pos = 0
    for chunk in (tiny_prompt, torch.tensor([2]), torch.tensor([3, 1, 0])):
        a = forward_with_cache(tiny_target.model, dynamic, chunk, pos)
        b = forward_with_cache(tiny_target.model, static, chunk, pos)
        torch.testing.assert_close(a, b, msg=f"diverged at position {pos}")
        pos += int(chunk.numel())
        assert cache_length(dynamic) == cache_length(static) == pos


def test_static_cache_refuses_to_overrun(tiny_target):
    """Running past the preallocated length must fail loudly.

    A static cache silently wrapping or truncating would corrupt attention in a
    way nothing downstream could detect.
    """
    cache = new_cache(tiny_target.model, max_length=8)
    forward_with_cache(tiny_target.model, cache, torch.zeros(8, dtype=torch.long), 0)
    with pytest.raises(ValueError, match="static cache holds 8 positions"):
        forward_with_cache(tiny_target.model, cache, torch.zeros(1, dtype=torch.long), 8)


def test_reset_allows_reuse_for_a_new_sequence(tiny_target, tiny_prompt):
    """Reuse is mandatory under graph capture, so it has to be exact."""
    cache = new_cache(tiny_target.model, MAX_CACHE_LEN)
    first = forward_with_cache(tiny_target.model, cache, tiny_prompt, 0)

    from specdec.cache_utils import reset_cache

    forward_with_cache(tiny_target.model, cache, torch.tensor([5, 5]), int(tiny_prompt.numel()))
    reset_cache(cache)
    assert cache_length(cache) == 0
    torch.testing.assert_close(
        first, forward_with_cache(tiny_target.model, cache, tiny_prompt, 0)
    )


# --------------------------------------------------------------------------
# The engines on top of it.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", GAMMAS)
def test_speculative_output_is_backend_independent(
    tiny_target, tiny_draft, tiny_prompt, static_pool, gamma
):
    """Greedy speculative decoding: static backend, token for token.

    tiny_draft is a genuinely poor predictor of tiny_target, so this run
    rejects constantly and rolls back on most iterations.
    """
    cfg = SamplingConfig(temperature=0.0)
    dynamic = SpeculativeDecoder(tiny_target, tiny_draft, gamma=gamma)
    static = SpeculativeDecoder(tiny_target, tiny_draft, gamma=gamma, caches=static_pool)

    a = dynamic.generate(tiny_prompt, max_new_tokens=32, cfg=cfg)
    b = static.generate(tiny_prompt, max_new_tokens=32, cfg=cfg)

    assert a.tokens == b.tokens
    assert b.extra["stats"].acceptance_rate < 1.0, (
        "this test is meant to exercise rollback; if nothing is ever rejected "
        "it proves nothing about the static backend's rollback"
    )


@pytest.mark.parametrize("gamma", GAMMAS)
def test_static_speculative_matches_target_only(
    tiny_target, tiny_draft, tiny_prompt, static_pool, gamma
):
    """The Phase 0 guarantee, restated against the static backend.

    Both sides project onto the same canonical vocabulary; without that the
    comparison would be between distributions over different id spaces.
    """
    cfg = SamplingConfig(temperature=0.0)
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=gamma, caches=static_pool)
    reference = generate_baseline(
        tiny_target,
        tiny_prompt,
        max_new_tokens=32,
        cfg=cfg,
        vocab_size=decoder.vocab_size,
        cache=static_pool.acquire(tiny_target.model, "baseline"),
    )
    assert decoder.generate(tiny_prompt, max_new_tokens=32, cfg=cfg).tokens == reference.tokens


def test_baseline_output_is_backend_independent(tiny_target, tiny_prompt, static_pool):
    cfg = SamplingConfig(temperature=0.0)
    kwargs = dict(prompt_ids=tiny_prompt, max_new_tokens=32, cfg=cfg)
    dynamic = generate_baseline(tiny_target, **kwargs)
    static = generate_baseline(
        tiny_target, cache=static_pool.acquire(tiny_target.model, "baseline"), **kwargs
    )
    assert dynamic.tokens == static.tokens


def test_sampled_runs_agree_given_the_same_seed(
    tiny_target, tiny_draft, tiny_prompt, static_pool
):
    """Not just greedy: with temperature the two backends must still coincide.

    Greedy hides small numerical differences behind an argmax. Seeding both
    runs identically means any divergence here is a real change in the
    probabilities the accept/reject test saw, not sampling noise.
    """
    cfg = SamplingConfig(temperature=1.0)
    dynamic = SpeculativeDecoder(tiny_target, tiny_draft, gamma=4)
    static = SpeculativeDecoder(tiny_target, tiny_draft, gamma=4, caches=static_pool)

    a = dynamic.generate(
        tiny_prompt, max_new_tokens=32, cfg=cfg, generator=torch.Generator().manual_seed(7)
    )
    b = static.generate(
        tiny_prompt, max_new_tokens=32, cfg=cfg, generator=torch.Generator().manual_seed(7)
    )
    assert a.tokens == b.tokens


def test_switching_drafts_does_not_disturb_the_target_cache(
    tiny_target, tiny_draft, tiny_prompt, static_pool
):
    """Two decoders sharing a target must share its cache, not fight over it.

    Phase 2 switches drafts mid-workload. If each draft's decoder brought its
    own target cache, every switch would silently invalidate the target's
    captured graphs -- overhead the controller manufactured rather than
    measured.
    """
    cfg = SamplingConfig(temperature=0.0)
    a = SpeculativeDecoder(tiny_target, tiny_draft, gamma=2, caches=static_pool)
    b = SpeculativeDecoder(tiny_target, tiny_target, gamma=2, caches=static_pool)

    first = a.generate(tiny_prompt, max_new_tokens=24, cfg=cfg)
    b.generate(tiny_prompt, max_new_tokens=24, cfg=cfg)
    again = a.generate(tiny_prompt, max_new_tokens=24, cfg=cfg)

    assert first.tokens == again.tokens
    target_caches = {k for k in static_pool._caches if k[1] == "target"}
    assert len(target_caches) == 1, f"target cache was not shared: {target_caches}"


def test_compile_requires_a_static_pool(tiny_target, tiny_draft):
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=4)
    with pytest.raises(ValueError, match="static K/V addresses"):
        decoder.compile()


def test_uncaptured_gamma_is_refused_rather_than_run_slowly(
    tiny_target, tiny_draft, tiny_prompt, static_pool, monkeypatch
):
    """A per-call gamma the target was not captured for must not fail quietly.

    It would still be *correct* -- the step just falls back to eager -- which
    is precisely the problem: the run gets several times slower with nothing
    to show why. Phase 2 varies draft depth, so this has to be loud.
    """
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=4, caches=static_pool)
    # Stand in for a capture: declare the shapes, and point the "compiled"
    # callable at the eager forward. What is under test is the dispatch, not
    # inductor.
    monkeypatch.setattr(tiny_target.model, "_specdec_decode_shapes", frozenset({1, 5}), False)
    monkeypatch.setattr(
        tiny_target.model, "_specdec_compiled_forward", tiny_target.model.forward, False
    )
    cfg = SamplingConfig(temperature=0.0)

    decoder.generate(tiny_prompt, max_new_tokens=8, cfg=cfg)  # gamma=4 -> width 5, captured
    with pytest.raises(ValueError, match=r"gamma=7 needs 8"):
        decoder.generate(tiny_prompt, max_new_tokens=8, cfg=cfg, gamma=7)


def test_controller_depths_are_all_checked_before_the_first_token(
    tiny_target, tiny_draft, tiny_prompt, static_pool, monkeypatch
):
    """Every depth a controller *might* pick has to be captured, not just the first.

    A controller only reaches its third candidate after several episodes, so
    checking lazily would let a request run for thousands of tokens and then
    fall off a cliff mid-generation. Checking the whole candidate set up front
    turns that into an error before any work is done.
    """
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=4, caches=static_pool)
    monkeypatch.setattr(tiny_target.model, "_specdec_decode_shapes", frozenset({1, 3, 5}), False)
    monkeypatch.setattr(
        tiny_target.model, "_specdec_compiled_forward", tiny_target.model.forward, False
    )
    cfg = SamplingConfig(temperature=0.0)

    # 2 and 4 are captured (widths 3 and 5); 9 and 12 are not.
    ok = DepthController(depths=(2, 4))
    decoder.generate(tiny_prompt, max_new_tokens=8, cfg=cfg, controller=ok)

    bad = DepthController(depths=(2, 9, 12))
    with pytest.raises(ValueError, match=r"gammas \[9, 12\] need widths \[10, 13\]"):
        decoder.generate(tiny_prompt, max_new_tokens=8, cfg=cfg, controller=bad)


def test_declared_decode_shapes_are_the_ones_actually_used(
    tiny_target, tiny_draft, tiny_prompt, static_pool, monkeypatch
):
    """``decode_shapes`` drives graph capture, so it must not drift from reality.

    A shape that is used but not declared runs eager and the speedup silently
    fails to appear; a shape declared but never used wastes a capture. Both are
    invisible without a check like this.
    """
    import specdec.cache_utils as cu

    gamma = 3
    real_forward = cu.forward_with_cache
    prefill_len = int(tiny_prompt.numel()) - 1
    # Attribute each forward to a role by *cache*, not by model: the
    # all-accepting scenario below uses one module in both roles, and the pool
    # is what tells them apart.
    used: dict[str, set[int]] = {"target": set(), "draft": set()}

    def role_of(cache) -> str:
        return next(key[1] for key, val in static_pool._caches.items() if val is cache)

    def spy(model, cache, tokens, start_pos):
        n = int(tokens.numel())
        if start_pos > 0 or n != prefill_len:  # skip the one variable-length prefill
            used[role_of(cache)].add(n)
        return real_forward(model, cache, tokens, start_pos)

    monkeypatch.setattr("specdec.speculative.forward_with_cache", spy)

    # A draft width of 2 only arises on an iteration that accepts every
    # proposal, which a poor draft never does -- so both regimes have to run
    # for the declared set to be covered.
    rejecting = SpeculativeDecoder(tiny_target, tiny_draft, gamma=gamma, caches=static_pool)
    accepting = SpeculativeDecoder(tiny_target, tiny_target, gamma=gamma, caches=static_pool)
    for decoder in (rejecting, accepting):
        decoder.generate(tiny_prompt, max_new_tokens=48, cfg=SamplingConfig(temperature=0.0))

    for role, declared in rejecting.decode_shapes.items():
        assert used[role] == set(declared), (
            f"{role}: declared {sorted(declared)}, used {sorted(used[role])}"
        )
