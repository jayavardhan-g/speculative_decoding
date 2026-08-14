"""Does compiling the decode step change what the engine produces?

Capturing the step as a CUDA graph is a pure performance change in principle:
the same model, the same accept/reject rule, the same canonical vocabulary.
In practice inductor generates a *shape-specialised* kernel for each input
width, and in bf16 two kernels computing the same quantity in different
reduction orders do not agree bit for bit. The engine leans on exactly that
agreement: proposals are drafted through a width-1 graph and verified through a
width-``gamma+1`` graph.

So these tests measure the gap rather than assume it away. The sharpest probe
is a model drafting for *itself*: under greedy decoding every proposal is that
model's own argmax, so the acceptance rate is precisely the rate at which the
two graph widths agree. Anything below 1.0 is shape-specialisation showing up,
and the engine is still correct -- it just spent a target pass discovering that
its own proposal was fine.

Run with:  pytest -m gpu

Shares the expensively loaded pool with ``test_real_models.py`` via the
session-scoped fixtures in conftest, and hands the models back uncompiled so
the eager guarantees there are still measured eagerly.
"""

from __future__ import annotations

import pytest
from conftest import (
    assert_matches_or_diverges_within_noise,
    measure_width_sensitivity,
    shape_agreement,
)

from specdec.baseline import generate_baseline
from specdec.cache_utils import CachePool
from specdec.compile_utils import compile_decode, is_compiled, uncompile, warmup_decode
from specdec.sampling import SamplingConfig
from specdec.speculative import SpeculativeDecoder

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

GAMMA = 4
MAX_CACHE_LEN = 1024
MAX_NEW = 48

# Floor for how often the width-1 and width-(gamma+1) compiled kernels must
# pick the same argmax, measured by having the target draft for itself. Set
# from measurement, not from hope: see the module docstring. A collapse well
# below this means the two graphs have genuinely diverged, which would make
# every acceptance statistic in later phases meaningless.
SHAPE_AGREEMENT_FLOOR = 0.95


@pytest.fixture(scope="module")
def compiled_pool(real_target, real_drafts, real_device):
    """Compile every model's decode steps, then undo it on teardown."""
    pool = CachePool(max_length=MAX_CACHE_LEN)
    shapes = {1, 2, GAMMA + 1}
    models = [(real_target, "target")] + [(d, "draft") for d in real_drafts.values()]
    for lm, role in models:
        compile_decode(lm.model, shapes)
        warmup_decode(lm.model, lambda m=lm, r=role: pool.acquire(m.model, r), shapes, real_device)
        # The self-drafting probe needs the target under both roles.
        if role == "target":
            warmup_decode(
                lm.model, lambda m=lm: pool.acquire(m.model, "draft"), shapes, real_device
            )
    yield pool
    for lm, _ in models:
        uncompile(lm.model)


@pytest.fixture(scope="module")
def compiled_envelope(compiled_pool, real_target, real_prompts) -> float:
    """Batch-width noise floor with the step compiled, measured once.

    Expected to be no smaller than the eager one: inductor emits a
    shape-specialised kernel per width, so this is eager's reordering plus
    whatever the compiler chose differently for each shape.
    """
    return measure_width_sensitivity(real_target.model, real_prompts["code"], compiled_pool)


def test_models_are_actually_compiled(compiled_pool, real_target, real_drafts):
    """Guards against the whole file silently testing the eager path."""
    assert is_compiled(real_target.model)
    assert all(is_compiled(d.model) for d in real_drafts.values())


def test_self_drafting_measures_shape_agreement(
    compiled_pool, real_target, real_prompts, real_device
):
    """The target drafting for itself: acceptance == kernel-width agreement.

    Under greedy decoding a model proposing for itself can only be rejected
    when the width-1 graph and the width-(gamma+1) graph disagree about the
    argmax, so this number is the shape-specialisation gap, isolated.
    """
    cfg = SamplingConfig(temperature=0.0)
    decoder = SpeculativeDecoder(real_target, real_target, gamma=GAMMA, caches=compiled_pool)

    # Every domain is measured before anything is asserted. Asserting inside
    # the loop meant a failure on the first domain left the other two
    # unevaluated, which is the opposite of what you want from the one test
    # that quantifies the shape-specialisation gap.
    rates = {}
    for domain, prompt_ids in real_prompts.items():
        stats = decoder.generate(prompt_ids, max_new_tokens=MAX_NEW, cfg=cfg).extra["stats"]
        agreed, verified = shape_agreement(stats, GAMMA)
        rates[domain] = (agreed / verified if verified else float("nan"), agreed, verified)

    report = "\n".join(
        f"  {d:<14} {r:.3f}  ({a}/{v} verified positions)" for d, (r, a, v) in rates.items()
    )
    failed = {d: v for d, v in rates.items() if not v[0] >= SHAPE_AGREEMENT_FLOOR}
    assert not failed, (
        f"the compiled width-1 and width-{GAMMA + 1} kernels disagreed too often on "
        f"{sorted(failed)}. Below the floor this stops being bf16 noise and starts being "
        f"a real divergence between the two graphs.\n{report}"
    )


@pytest.mark.parametrize("gamma", [1, GAMMA])
def test_compiled_speculative_matches_compiled_baseline(
    compiled_pool, compiled_envelope, real_target, real_drafts, real_prompts, tokenizer, gamma
):
    """The Phase 0 guarantee, restated for what the compiled engine can promise.

    The eager engine matches the baseline token for token; that is asserted
    strictly in ``test_real_models.py`` and it holds because eager forwards are
    bit-identical across batch widths. Compilation gives that up: inductor
    emits a shape-specialised kernel per width, the engine drafts through
    width 1 and verifies through width ``gamma+1``, and bf16 logits contain
    exact ties. A one-ulp disagreement at a tied position flips the token.

    So the bar here is: identical output, *or* a first difference at a position
    where the target itself had no meaningful preference. A divergence with a
    decisive margin still fails, because that would mean the two paths disagree
    about the distribution rather than about a coin flip.
    """
    cfg = SamplingConfig(temperature=0.0)
    eos = {tokenizer.eos_token_id}
    canonical = min([real_target.vocab_size, *(d.vocab_size for d in real_drafts.values())])
    margins = []

    for domain, prompt_ids in real_prompts.items():
        reference = generate_baseline(
            real_target,
            prompt_ids,
            max_new_tokens=MAX_NEW,
            cfg=cfg,
            eos_token_ids=eos,
            vocab_size=canonical,
            cache=compiled_pool.acquire(real_target.model, "target"),
        )
        for name, draft in real_drafts.items():
            decoder = SpeculativeDecoder(
                real_target, draft, gamma=gamma, eos_token_ids=eos, caches=compiled_pool
            )
            result = decoder.generate(prompt_ids, max_new_tokens=MAX_NEW, cfg=cfg)
            margin = assert_matches_or_diverges_within_noise(
                real_target, prompt_ids, result.tokens, reference.tokens,
                canonical, compiled_pool, tokenizer, compiled_envelope,
                context=f"{name} @ gamma={gamma} on {domain!r}",
            )
            if margin is not None:
                margins.append((domain, name, margin))

    print(
        f"\ngamma={gamma}: {len(margins)} of {len(real_prompts) * len(real_drafts)} runs diverged, "
        f"all within the {compiled_envelope:.5f} batch-width noise floor"
        + (f" (margins {[round(m, 5) for _, _, m in margins]})" if margins else "")
    )


def test_acceptance_survives_compilation(compiled_pool, real_target, real_drafts, real_prompts):
    """Acceptance rates must stay plausible once the step is captured.

    Phases 1 and 2 read these statistics to decide which draft to run, so they
    have to mean the same thing compiled as they did eager. The eager floor
    lives in ``test_real_models.py``; this is its compiled twin, and a drop
    below it would point at the captured graphs having desynchronised from the
    cache rather than at the draft being poor.
    """
    cfg = SamplingConfig(temperature=0.0)
    for domain, prompt_ids in real_prompts.items():
        for name, draft in real_drafts.items():
            decoder = SpeculativeDecoder(
                real_target, draft, gamma=GAMMA, caches=compiled_pool
            )
            rate = decoder.generate(
                prompt_ids, max_new_tokens=MAX_NEW, cfg=cfg
            ).extra["stats"].acceptance_rate
            assert rate > 0.25, (
                f"{name} on {domain!r}: acceptance {rate:.3f} under compilation is "
                "implausibly low for a same-family draft"
            )


def test_repeated_generation_is_stable(compiled_pool, real_target, real_drafts, real_prompts):
    """The same prompt twice through captured graphs must give the same output.

    Graph replay reuses one set of buffers, so a cache that was not properly
    reset, or an output read after the next replay overwrote it, would show up
    as the second run differing from the first -- and only the second.
    """
    cfg = SamplingConfig(temperature=0.0)
    prompt_ids = next(iter(real_prompts.values()))
    draft = next(iter(real_drafts.values()))
    decoder = SpeculativeDecoder(real_target, draft, gamma=GAMMA, caches=compiled_pool)

    runs = [decoder.generate(prompt_ids, max_new_tokens=MAX_NEW, cfg=cfg).tokens for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
