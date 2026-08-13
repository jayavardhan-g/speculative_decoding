"""Unit tests for the shared logits -> probs path."""

from __future__ import annotations

import math

import pytest
import torch

from specdec.sampling import SamplingConfig, align_vocab, logits_to_probs


def test_greedy_is_a_point_mass():
    logits = torch.tensor([1.0, 5.0, 2.0, 4.0])
    probs = logits_to_probs(logits, SamplingConfig(temperature=0.0))
    assert probs.sum().item() == pytest.approx(1.0)
    assert probs.argmax().item() == 1
    assert probs[1].item() == pytest.approx(1.0)


def test_temperature_scales_logits():
    logits = torch.tensor([0.0, 1.0])
    hot = logits_to_probs(logits, SamplingConfig(temperature=2.0))
    cold = logits_to_probs(logits, SamplingConfig(temperature=0.5))
    # Lower temperature concentrates mass on the argmax.
    assert cold[1] > hot[1]
    assert hot[1].item() == pytest.approx(1 / (1 + math.exp(-0.5)))


def test_top_k_masks_everything_below_the_kth():
    logits = torch.tensor([1.0, 5.0, 2.0, 4.0])
    probs = logits_to_probs(logits, SamplingConfig(temperature=1.0, top_k=2))
    assert probs[0].item() == 0.0
    assert probs[2].item() == 0.0
    assert probs.sum().item() == pytest.approx(1.0)


def test_top_p_keeps_the_token_that_crosses_the_threshold():
    # Softmax of these is roughly [0.643, 0.236, 0.087, 0.032].
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
    probs = logits_to_probs(logits, SamplingConfig(temperature=1.0, top_p=0.8))
    # 0.643 alone is under 0.8, so the second token must survive; the third
    # takes the cumulative past 0.8 and must not.
    assert probs[0] > 0
    assert probs[1] > 0
    assert probs[2].item() == 0.0
    assert probs[3].item() == 0.0
    assert probs.sum().item() == pytest.approx(1.0)


def test_top_p_always_keeps_the_argmax():
    """A top-1 token heavier than top_p must not leave an empty distribution."""
    logits = torch.tensor([10.0, 0.0, 0.0])
    probs = logits_to_probs(logits, SamplingConfig(temperature=1.0, top_p=0.1))
    assert probs[0].item() == pytest.approx(1.0)
    assert probs.sum().item() == pytest.approx(1.0)


def test_align_vocab_pads_with_negative_infinity():
    logits = torch.tensor([1.0, 2.0])
    widened = align_vocab(logits, 4)
    assert widened.shape == (4,)
    assert torch.isneginf(widened[2:]).all()
    # Padding slots must carry exactly zero probability.
    probs = logits_to_probs(widened, SamplingConfig(temperature=1.0))
    assert probs[2:].sum().item() == 0.0


def test_align_vocab_is_identity_at_equal_width():
    logits = torch.randn(5)
    assert torch.equal(align_vocab(logits, 5), logits)


def test_align_vocab_preserves_batch_dims():
    logits = torch.randn(3, 7, 5)
    assert align_vocab(logits, 9).shape == (3, 7, 9)


@pytest.mark.parametrize(
    "kwargs",
    [{"temperature": -1.0}, {"top_k": 0}, {"top_p": 0.0}, {"top_p": 1.5}],
)
def test_invalid_configs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SamplingConfig(**kwargs)
