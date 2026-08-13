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

from conftest import REAL_PROMPTS, divergence_report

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


@pytest.mark.parametrize("domain", sorted(REAL_PROMPTS))
@pytest.mark.parametrize("gamma", [1, 4, 8])
def test_greedy_matches_target_only(real_target, real_drafts, real_prompts, tokenizer, domain, gamma):
    """Token-for-token equality with target-only greedy decoding."""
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
        assert result.tokens == reference.tokens, (
            f"{name} @ gamma={gamma} on {domain!r} diverged from target-only greedy:\n"
            + divergence_report(result.tokens, reference.tokens, tokenizer)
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


@pytest.mark.parametrize("gamma", [1, 4, 8])
def test_verification_rows_equal_one_token_forwards(real_target, real_prompts, gamma):
    """The property greedy exactness actually rests on, isolated.

    The baseline reads the target's distribution from a width-1 forward; the
    engine reads it from row j of a width-(gamma+1) verification pass. Every
    downstream guarantee assumes those are the same distribution. This checks
    it directly, which is far sharper than comparing generated text: bf16
    logits contain *exact ties* (two ids at the identical value, broken by
    index order), so if the two widths disagreed by even one bit, greedy
    output would diverge at the first tie and the token comparison would only
    tell you that it had, not why.

    Bit-exact is the bar. Anything else means the engine is sampling from a
    slightly different model than the baseline is.
    """
    prompt_ids = real_prompts["code"]
    model = real_target.model
    pool = CachePool(max_length=512)
    L = int(prompt_ids.numel())
    feed = torch.cat(
        [prompt_ids[L - 1:], torch.full((gamma,), 100, dtype=torch.long, device=prompt_ids.device)]
    )

    wide_cache = pool.acquire(model, "wide")
    forward_with_cache(model, wide_cache, prompt_ids[: L - 1], 0)
    wide = forward_with_cache(model, wide_cache, feed, L - 1).float()

    narrow_cache = pool.acquire(model, "narrow")
    forward_with_cache(model, narrow_cache, prompt_ids[: L - 1], 0)
    narrow = torch.stack(
        [
            forward_with_cache(model, narrow_cache, feed[j: j + 1], L - 1 + j)[-1].float()
            for j in range(gamma + 1)
        ]
    )

    for j in range(gamma + 1):
        d = float((wide[j] - narrow[j]).abs().max())
        assert d == 0.0, (
            f"row {j} of a width-{gamma + 1} verification differs from the width-1 forward "
            f"at the same position by {d}. Greedy exactness against the baseline cannot "
            "hold if the two widths disagree."
        )


def test_greedy_logits_contain_exact_ties(real_target, real_prompts):
    """Documents *why* exactness is fragile here, by measuring it.

    bf16 has ~3 decimal digits of mantissa, so at this scale two different
    tokens routinely land on the identical logit value and `argmax` picks
    whichever has the lower id. That makes greedy decoding exquisitely
    sensitive: any change that perturbs a logit by one ulp -- a different
    kernel, a different batch width, a different vocabulary truncation -- can
    flip the token and redirect the whole sequence.

    This is not asserting ties are good. It is pinning down the reason the
    surrounding tests have to be bit-exact rather than approximate.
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
