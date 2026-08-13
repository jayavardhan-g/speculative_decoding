"""Correctness on the real Qwen2.5 pool.

The tiny-model tests carry the statistical weight; these confirm the same
guarantees hold with real checkpoints, real vocabulary widths (152064 target vs
151936 draft) and bf16 arithmetic -- where numerical noise in the ``p(x)/q(x)``
ratio is a genuine concern that toy float32 models do not surface.

Run with:  pytest -m gpu
"""

from __future__ import annotations

import pytest
import torch

from conftest import (
    REAL_PROMPTS,
    assert_matches_or_diverges_within_noise,
    measure_width_sensitivity,
)

from specdec.baseline import generate_baseline
from specdec.cache_utils import CachePool, forward_with_cache
from specdec.compile_utils import is_compiled
from specdec.sampling import SamplingConfig
from specdec.speculative import SpeculativeDecoder

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(autouse=True)
def _require_eager(real_target, real_drafts):
    """These are the *eager* guarantees, so make sure that is what runs.

    ``test_compiled_correctness.py`` shares this pool and compiles the models
    in place. It undoes that on teardown, but a leak would silently turn this
    file into a second copy of the compiled suite.
    """
    for lm in [real_target, *real_drafts.values()]:
        assert not is_compiled(lm.model), f"{lm.name} arrived here still compiled"


@pytest.fixture(scope="module")
def eager_pool() -> CachePool:
    return CachePool(max_length=512)


@pytest.fixture(scope="module")
def eager_envelope(real_target, real_prompts, eager_pool) -> float:
    """The batch-width noise floor for this target, measured once.

    Every tolerance in this file is derived from this number rather than
    picked, so the tests stay honest if the pool or the hardware changes.
    """
    return measure_width_sensitivity(real_target.model, real_prompts["code"], eager_pool)


@pytest.mark.parametrize("domain", sorted(REAL_PROMPTS))
@pytest.mark.parametrize("gamma", [1, 4, 8])
def test_greedy_matches_target_only(
    real_target, real_drafts, real_prompts, tokenizer, eager_pool, eager_envelope, domain, gamma
):
    """Greedy speculative decoding reproduces target-only greedy decoding.

    Exactly, wherever the arithmetic allows it. The engine reads `p` from a
    width-(gamma+1) verification and the baseline from a width-1 forward, and
    on this target those differ by ``eager_envelope`` purely from GEMM batch
    width -- so where the model's own top-2 margin falls inside that, either
    token is a legitimate argmax and the sequences may part. Anywhere else,
    they must agree token for token.
    """
    cfg = SamplingConfig(temperature=0.0)
    prompt_ids = real_prompts[domain]
    eos = {tokenizer.eos_token_id}

    # Both sides must be projected onto the same canonical vocabulary. The
    # target's embedding is wider than the drafts' (152064 vs 151936), and
    # comparing a baseline sampled over the full width against a speculative
    # run sampled over the narrow one proves nothing about either.
    canonical = min([real_target.vocab_size, *(d.vocab_size for d in real_drafts.values())])
    reference = generate_baseline(
        real_target,
        prompt_ids,
        max_new_tokens=64,
        cfg=cfg,
        eos_token_ids=eos,
        vocab_size=canonical,
    )

    for name, draft in real_drafts.items():
        decoder = SpeculativeDecoder(real_target, draft, gamma=gamma, eos_token_ids=eos)
        assert decoder.vocab_size == canonical
        result = decoder.generate(prompt_ids, max_new_tokens=64, cfg=cfg)
        assert_matches_or_diverges_within_noise(
            real_target, prompt_ids, result.tokens, reference.tokens, canonical,
            eager_pool, tokenizer, eager_envelope,
            context=f"{name} @ gamma={gamma} on {domain!r}",
        )


@pytest.mark.parametrize("domain", sorted(REAL_PROMPTS))
def test_acceptance_rate_is_plausible(real_target, real_drafts, real_prompts, domain):
    """Sanity floor: a same-family draft should not be near-zero acceptance.

    This is a smoke test, not a performance claim -- Phase 3 does the real
    measurement. It exists to catch a silently misaligned verification pass,
    which shows up as an acceptance rate barely above chance.
    """
    cfg = SamplingConfig(temperature=0.0)
    prompt_ids = real_prompts[domain]

    for name, draft in real_drafts.items():
        decoder = SpeculativeDecoder(real_target, draft, gamma=4)
        result = decoder.generate(prompt_ids, max_new_tokens=64, cfg=cfg)
        rate = result.extra["stats"].acceptance_rate
        assert rate > 0.25, (
            f"{name} on {domain!r}: acceptance rate {rate:.3f} is implausibly low for a "
            "same-family draft -- suspect misaligned verification indexing"
        )


def test_batch_width_perturbs_logits_only_slightly(real_target, real_prompts, eager_envelope):
    """Quantify the one thing that stops greedy output being bit-reproducible.

    The engine reads the target's distribution from row j of a
    width-(gamma+1) verification; target-only decoding reads it from a width-1
    forward. Same query, same keys, same arithmetic on paper -- only the GEMM
    batch dimension differs, which changes tiling and accumulation order.

    On Qwen2.5-0.5B this difference is exactly 0. On Qwen2.5-14B it is 0.25,
    about two bf16 ulps at logit magnitude ~20. That is small, but the
    surrounding tests cannot assert bit-equality because of it, so it gets
    measured explicitly rather than discovered as a mystery failure.

    The bar is "a few ulps, not a structural error": a misindexed verification
    or a stale cache would move logits by whole units, not fractions.
    """
    print(f"\nbatch-width sensitivity of {real_target.name}: {eager_envelope:.6f}")
    assert eager_envelope < 2.0, (
        f"logits moved by {eager_envelope} when only the batch width changed. That is far "
        "beyond floating-point reordering -- suspect the verification pass is reading a "
        "different position than it thinks."
    )


def test_greedy_logits_contain_exact_ties(real_target, real_prompts):
    """Documents *why* exactness is fragile here, by measuring it.

    bf16 has ~3 decimal digits of mantissa, so at this scale two different
    tokens routinely land on the identical logit value and `argmax` picks
    whichever has the lower id. That makes greedy decoding exquisitely
    sensitive: any change that perturbs a logit by one ulp -- a different
    kernel, a different batch width, a different vocabulary truncation -- can
    flip the token and redirect the whole sequence.

    This is not asserting ties are good. It is pinning down why the tolerance
    in the surrounding tests has to exist at all, and why it is expressed as a
    logit margin rather than as a token-error rate.
    """
    prompt_ids = real_prompts["code"]
    cache = CachePool(max_length=512).acquire(real_target.model, "ties")
    logits = forward_with_cache(real_target.model, cache, prompt_ids, 0).float()
    top2 = logits.topk(2, dim=-1).values
    gaps = (top2[:, 0] - top2[:, 1]).tolist()
    exact_ties = sum(1 for g in gaps if g == 0.0)
    print(
        f"\n{exact_ties}/{len(gaps)} prompt positions have an exact top-1/top-2 tie; "
        f"min nonzero gap {min((g for g in gaps if g > 0), default=float('nan')):.6f}"
    )
    assert all(g >= 0 for g in gaps)


def test_vocab_widths_differ_as_expected(real_target, real_drafts):
    """Guards the align_vocab path against silently becoming a no-op."""
    assert any(d.vocab_size != real_target.vocab_size for d in real_drafts.values()), (
        "expected at least one draft with a narrower embedding than the target"
    )
