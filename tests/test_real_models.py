"""Correctness on the real Qwen2.5 pool.

The tiny-model tests carry the statistical weight; these confirm the same
guarantees hold with real checkpoints, real vocabulary widths (152064 target vs
151936 draft) and bf16 arithmetic -- where numerical noise in the ``p(x)/q(x)``
ratio is a genuine concern that toy float32 models do not surface.

Run with:  pytest -m gpu
"""

from __future__ import annotations

import pytest

from conftest import REAL_PROMPTS

from specdec.baseline import generate_baseline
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

    reference = generate_baseline(
        real_target, prompt_ids, max_new_tokens=64, cfg=cfg, eos_token_ids=eos
    )

    for name, draft in real_drafts.items():
        decoder = SpeculativeDecoder(real_target, draft, gamma=gamma, eos_token_ids=eos)
        result = decoder.generate(prompt_ids, max_new_tokens=64, cfg=cfg)
        assert result.tokens == reference.tokens, (
            f"{name} @ gamma={gamma} on {domain!r} diverged from target-only greedy:\n"
            f"  speculative: {tokenizer.decode(result.tokens)!r}\n"
            f"  target-only: {tokenizer.decode(reference.tokens)!r}"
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


def test_vocab_widths_differ_as_expected(real_target, real_drafts):
    """Guards the align_vocab path against silently becoming a no-op."""
    assert any(d.vocab_size != real_target.vocab_size for d in real_drafts.values()), (
        "expected at least one draft with a narrower embedding than the target"
    )
