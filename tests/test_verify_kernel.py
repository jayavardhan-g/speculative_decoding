"""The central correctness test: does the accept/reject kernel emit ``p``?

This is the test that catches the failure mode the project brief warns about --
a verification rule that is subtly wrong, still produces fluent text, and
silently samples from something other than the target distribution.

It runs on pure synthetic distributions with no models involved, so it can
afford enough samples to actually have statistical power.
"""

from __future__ import annotations

import pytest
import torch
from scipy import stats

from specdec.sampling import SamplingConfig, sample_from_probs
from specdec.speculative import verify_and_correct

N_SAMPLES = 60_000
VOCAB = 8


def _random_distribution(gen: torch.Generator, vocab: int = VOCAB) -> torch.Tensor:
    logits = torch.randn(vocab, generator=gen) * 2.0
    return torch.softmax(logits, dim=-1)


def _first_emitted(proposals: torch.Tensor, n_accepted: int, next_token: torch.Tensor) -> int:
    """The first token the iteration commits to."""
    return int(proposals[0]) if n_accepted >= 1 else int(next_token)


def _run_trials(p_probs, q_probs, k, gen, n=N_SAMPLES):
    counts = torch.zeros(p_probs.shape[-1])
    cfg = SamplingConfig(temperature=1.0)
    for _ in range(n):
        proposals = torch.stack(
            [sample_from_probs(q_probs[i], gen) for i in range(k)]
        )
        n_acc, tok = verify_and_correct(proposals, q_probs, p_probs, cfg, gen)
        counts[_first_emitted(proposals, n_acc, tok)] += 1
    return counts


def _assert_matches(counts: torch.Tensor, expected_probs: torch.Tensor, alpha=1e-4):
    n = counts.sum().item()
    expected = (expected_probs * n).numpy()
    keep = expected > 5  # chi-square validity condition
    _, pvalue = stats.chisquare(counts.numpy()[keep], expected[keep])
    tv = 0.5 * (counts / n - expected_probs).abs().sum().item()
    assert pvalue > alpha, (
        f"emitted distribution differs from target: chi-square p={pvalue:.3g}, "
        f"total-variation distance={tv:.4f}"
    )
    return tv


@pytest.mark.parametrize("k", [1, 2, 4])
def test_emitted_token_is_distributed_as_the_target(k):
    """The whole point: emitted ~ p exactly, regardless of what q is."""
    gen = torch.Generator().manual_seed(1234)
    p_probs = torch.stack([_random_distribution(gen) for _ in range(k + 1)])
    q_probs = torch.stack([_random_distribution(gen) for _ in range(k)])

    counts = _run_trials(p_probs, q_probs, k, gen)
    tv = _assert_matches(counts, p_probs[0])
    assert tv < 0.02


def test_correct_even_when_the_draft_is_adversarial():
    """A draft that is confidently wrong must still not bias the output."""
    gen = torch.Generator().manual_seed(7)
    p = _random_distribution(gen)
    # q puts almost all its mass on p's *least* likely token.
    q = torch.full((VOCAB,), 1e-3)
    q[p.argmin()] = 1.0
    q = q / q.sum()

    p_probs = torch.stack([p, _random_distribution(gen)])
    q_probs = q.unsqueeze(0)

    counts = _run_trials(p_probs, q_probs, k=1, gen=gen)
    _assert_matches(counts, p)


def test_correct_when_draft_and_target_are_identical():
    """q == p should accept ~always and still emit p."""
    gen = torch.Generator().manual_seed(11)
    p = _random_distribution(gen)
    p_probs = torch.stack([p, p])
    q_probs = p.unsqueeze(0)

    counts = _run_trials(p_probs, q_probs, k=1, gen=gen, n=20_000)
    _assert_matches(counts, p)


def test_draft_never_wins_on_a_token_the_target_forbids():
    """If p(x) == 0 the proposal must always be rejected."""
    gen = torch.Generator().manual_seed(3)
    p = torch.zeros(VOCAB)
    p[:4] = 0.25
    q = torch.zeros(VOCAB)
    q[5] = 1.0  # draft always proposes a token the target rules out

    p_probs = torch.stack([p, p])
    q_probs = q.unsqueeze(0)
    cfg = SamplingConfig(temperature=1.0)

    for _ in range(500):
        proposals = torch.tensor([5])
        n_acc, tok = verify_and_correct(proposals, q_probs, p_probs, cfg, gen)
        assert n_acc == 0, "target assigned zero probability but the token was accepted"
        assert int(tok) < 4


def test_greedy_accepts_exactly_when_the_draft_matches_the_argmax():
    gen = torch.Generator().manual_seed(5)
    cfg = SamplingConfig(temperature=0.0)
    for _ in range(200):
        p_probs = torch.zeros(3, VOCAB)
        argmaxes = torch.randint(0, VOCAB, (3,), generator=gen)
        p_probs[torch.arange(3), argmaxes] = 1.0
        q_probs = torch.stack([_random_distribution(gen) for _ in range(2)])
        proposals = torch.stack([sample_from_probs(q_probs[i], gen) for i in range(2)])

        n_acc, tok = verify_and_correct(proposals, q_probs, p_probs, cfg, gen)

        expected_accepted = 0
        for i in range(2):
            if int(proposals[i]) == int(argmaxes[i]):
                expected_accepted += 1
            else:
                break
        assert n_acc == expected_accepted
        assert int(tok) == int(argmaxes[expected_accepted])


def test_greedy_general_rule_agrees_with_the_special_case():
    """The greedy branch is an optimisation; it must match the general rule.

    Running the sampling path with a one-hot ``p`` should give the same answer
    as the greedy shortcut, since min(1, p(x)/q(x)) is 0 or 1 for one-hot p.
    """
    gen = torch.Generator().manual_seed(17)
    sampling_cfg = SamplingConfig(temperature=1.0)
    greedy_cfg = SamplingConfig(temperature=0.0)

    for _ in range(300):
        argmaxes = torch.randint(0, VOCAB, (3,), generator=gen)
        p_probs = torch.zeros(3, VOCAB)
        p_probs[torch.arange(3), argmaxes] = 1.0
        q_probs = torch.stack([_random_distribution(gen) for _ in range(2)])
        proposals = torch.stack([sample_from_probs(q_probs[i], gen) for i in range(2)])

        greedy = verify_and_correct(proposals, q_probs, p_probs, greedy_cfg, gen)
        general = verify_and_correct(proposals, q_probs, p_probs, sampling_cfg, gen)
        assert greedy[0] == general[0]
        assert int(greedy[1]) == int(general[1])


def test_shape_mismatch_is_caught():
    cfg = SamplingConfig()
    with pytest.raises(ValueError):
        verify_and_correct(
            torch.tensor([1, 2]), torch.rand(2, VOCAB), torch.rand(2, VOCAB), cfg
        )
