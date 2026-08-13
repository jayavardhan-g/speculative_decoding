"""End-to-end engine correctness on tiny models.

The kernel test proves the accept/reject *rule* is right. This one proves the
engine wired around it is right: cache indexing, cache rollback after a
rejection, vocab alignment between differently-sized checkpoints, and the
chaining of iterations. Those are the parts where a bug shows up as
"plausible text, wrong distribution".
"""

from __future__ import annotations

import itertools

import pytest
import torch
from scipy import stats

from specdec.baseline import generate_baseline
from specdec.cache_utils import forward_with_cache, new_cache
from specdec.sampling import SamplingConfig, logits_to_probs
from specdec.speculative import SpeculativeDecoder

GAMMAS = [1, 2, 3, 5]


@pytest.fixture(scope="session")
def canonical_vocab(tiny_target, tiny_draft) -> int:
    """The id space the pool agrees on: the narrowest embedding in it.

    Both the baseline and the speculative path must be projected onto this,
    otherwise they are sampling over different id spaces and comparing them
    proves nothing.
    """
    return min(tiny_target.vocab_size, tiny_draft.vocab_size)


# --------------------------------------------------------------------------
# Greedy: exact token-for-token equality with target-only decoding.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", GAMMAS)
def test_greedy_matches_target_only_exactly(
    tiny_target, tiny_draft, tiny_prompt, canonical_vocab, gamma
):
    cfg = SamplingConfig(temperature=0.0)
    reference = generate_baseline(
        tiny_target, tiny_prompt, max_new_tokens=24, cfg=cfg, vocab_size=canonical_vocab
    )

    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=gamma)
    assert decoder.vocab_size == canonical_vocab
    result = decoder.generate(tiny_prompt, max_new_tokens=24, cfg=cfg)

    assert result.tokens == reference.tokens, (
        f"gamma={gamma}: speculative output diverged from target-only greedy decoding\n"
        f"  speculative: {result.tokens}\n"
        f"  target-only: {reference.tokens}"
    )


@pytest.mark.parametrize("gamma", GAMMAS)
def test_greedy_is_correct_with_the_draft_as_its_own_target(tiny_target, tiny_prompt, gamma):
    """Draft == target should accept everything and still be exact."""
    cfg = SamplingConfig(temperature=0.0)
    reference = generate_baseline(tiny_target, tiny_prompt, max_new_tokens=16, cfg=cfg)

    decoder = SpeculativeDecoder(tiny_target, tiny_target, gamma=gamma)
    result = decoder.generate(tiny_prompt, max_new_tokens=16, cfg=cfg)

    assert result.tokens == reference.tokens
    stats_ = result.extra["stats"]
    assert stats_.acceptance_rate == pytest.approx(1.0), (
        "a draft identical to the target should never be rejected; "
        f"got {stats_.acceptance_rate:.3f}"
    )


@pytest.mark.parametrize("gamma", GAMMAS)
def test_greedy_matches_under_top_p_and_top_k(
    tiny_target, tiny_draft, tiny_prompt, canonical_vocab, gamma
):
    """Warpers must be applied identically on both paths."""
    cfg = SamplingConfig(temperature=0.0, top_k=4, top_p=0.9)
    reference = generate_baseline(
        tiny_target, tiny_prompt, max_new_tokens=16, cfg=cfg, vocab_size=canonical_vocab
    )
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=gamma)
    result = decoder.generate(tiny_prompt, max_new_tokens=16, cfg=cfg)
    assert result.tokens == reference.tokens


# --------------------------------------------------------------------------
# Sampling: the emitted distribution must equal the target's, statistically.
# --------------------------------------------------------------------------


def _analytic_joint(target, prompt, cfg, vocab: int) -> torch.Tensor:
    """Exact distribution over the first two generated tokens, from the target.

    Computed by enumerating both positions rather than by sampling, so the test
    compares against ground truth instead of against another noisy estimate.
    ``vocab`` is the canonical width, applied exactly as the engine applies it.
    """
    from specdec.sampling import align_vocab

    cache = new_cache()
    logits = forward_with_cache(target.model, cache, prompt, 0)[-1]
    p1 = logits_to_probs(align_vocab(logits, vocab), cfg)

    joint = torch.zeros(vocab, vocab)
    for t1 in range(vocab):
        if p1[t1] == 0:
            continue
        extended = torch.cat([prompt, torch.tensor([t1])])
        cache2 = new_cache()
        logits2 = forward_with_cache(target.model, cache2, extended, 0)[-1]
        joint[t1] = p1[t1] * logits_to_probs(align_vocab(logits2, vocab), cfg)
    return joint


@pytest.mark.slow
@pytest.mark.parametrize("gamma", [1, 3])
def test_sampled_two_token_distribution_matches_target(
    tiny_target, tiny_draft, tiny_prompt, canonical_vocab, gamma
):
    n_samples = 12_000
    vocab = canonical_vocab
    cfg = SamplingConfig(temperature=1.0)

    expected = _analytic_joint(tiny_target, tiny_prompt, cfg, vocab)

    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=gamma)
    gen = torch.Generator().manual_seed(20250813 + gamma)
    counts = torch.zeros(vocab, vocab)
    for _ in range(n_samples):
        out = decoder.generate(tiny_prompt, max_new_tokens=2, cfg=cfg, generator=gen)
        assert len(out.tokens) == 2
        counts[out.tokens[0], out.tokens[1]] += 1

    observed = counts.flatten().numpy()
    expected_counts = (expected.flatten() * n_samples).numpy()
    keep = expected_counts > 5
    # Renormalise the retained cells so the two vectors sum to the same total,
    # which chisquare requires.
    obs, exp = observed[keep], expected_counts[keep]
    exp = exp * (obs.sum() / exp.sum())
    _, pvalue = stats.chisquare(obs, exp)

    tv = 0.5 * (counts / n_samples - expected).abs().sum().item()
    assert pvalue > 1e-4, (
        f"gamma={gamma}: two-token output distribution differs from target-only.\n"
        f"  chi-square p = {pvalue:.3g}, total-variation distance = {tv:.4f}"
    )
    assert tv < 0.03, f"gamma={gamma}: total-variation distance {tv:.4f} too large"


@pytest.mark.slow
def test_sampled_distribution_matches_under_temperature_and_top_p(
    tiny_target, tiny_draft, tiny_prompt, canonical_vocab
):
    """Warped sampling must be preserved too, not just plain temperature 1."""
    n_samples = 12_000
    vocab = canonical_vocab
    cfg = SamplingConfig(temperature=0.7, top_p=0.9)

    expected = _analytic_joint(tiny_target, tiny_prompt, cfg, vocab)
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=3)
    gen = torch.Generator().manual_seed(99)
    counts = torch.zeros(vocab, vocab)
    for _ in range(n_samples):
        out = decoder.generate(tiny_prompt, max_new_tokens=2, cfg=cfg, generator=gen)
        counts[out.tokens[0], out.tokens[1]] += 1

    tv = 0.5 * (counts / n_samples - expected).abs().sum().item()
    assert tv < 0.03, f"total-variation distance {tv:.4f} too large under temp/top-p"


# --------------------------------------------------------------------------
# Engine bookkeeping.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gamma,max_new", list(itertools.product([1, 2, 4], [1, 5, 17])))
def test_generates_exactly_the_requested_number_of_tokens(
    tiny_target, tiny_draft, tiny_prompt, gamma, max_new
):
    """An iteration emits up to gamma+1 tokens; overshoot must be trimmed."""
    cfg = SamplingConfig(temperature=0.0)
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=gamma)
    result = decoder.generate(tiny_prompt, max_new_tokens=max_new, cfg=cfg)
    assert len(result.tokens) == max_new


def test_stats_are_self_consistent(tiny_target, tiny_draft, tiny_prompt):
    cfg = SamplingConfig(temperature=1.0)
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=4)
    gen = torch.Generator().manual_seed(0)
    result = decoder.generate(tiny_prompt, max_new_tokens=40, cfg=cfg, generator=gen)
    s = result.extra["stats"]

    assert s.n_proposed == 4 * s.n_iterations
    assert s.n_accepted == sum(s.accepted_per_iteration)
    assert 0.0 <= s.acceptance_rate <= 1.0
    assert all(0 <= n <= 4 for n in s.accepted_per_iteration)
    # One verification pass per iteration, plus the one prefill. Prefill is a
    # separate pass rather than being folded into the first verification so
    # that every verification is the same shape and can be graph-captured.
    assert result.n_target_forwards == s.n_iterations + 1
    assert result.n_draft_forwards == 4 * s.n_iterations + 1
    # Speculation is only worth anything if it beats one token per target pass.
    assert s.mean_accepted_per_iteration >= 1.0


def test_eos_stops_generation(tiny_target, tiny_draft, tiny_prompt, canonical_vocab):
    """Generation must stop at EOS even when EOS lands mid-accepted-block."""
    cfg = SamplingConfig(temperature=0.0)
    reference = generate_baseline(
        tiny_target, tiny_prompt, max_new_tokens=24, cfg=cfg, vocab_size=canonical_vocab
    )
    eos = reference.tokens[6]

    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=4, eos_token_ids={eos})
    result = decoder.generate(tiny_prompt, max_new_tokens=24, cfg=cfg)

    assert eos in result.tokens
    assert result.tokens.index(eos) == len(result.tokens) - 1, (
        "nothing may be emitted after EOS"
    )


def test_cache_desync_is_detected(tiny_target, tiny_prompt):
    """The engine's safety net: a stale cache must raise, not silently corrupt."""
    cache = new_cache()
    forward_with_cache(tiny_target.model, cache, tiny_prompt, 0)
    with pytest.raises(ValueError, match="out of sync"):
        forward_with_cache(tiny_target.model, cache, torch.tensor([1]), 0)
