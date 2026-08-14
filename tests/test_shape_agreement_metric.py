"""The measurement behind the self-drafting GPU test, checked on CPU.

`test_compiled_correctness.py::test_self_drafting_measures_shape_agreement`
claims to report how often the width-1 and width-(gamma+1) compiled kernels
pick the same argmax. It costs ~40 minutes of GPU to run and a cold 14B load
to reach, so the arithmetic it depends on is pinned here instead, where it
runs in milliseconds against synthetic counts.

This exists because the original version of that test did *not* measure what
it claimed. It used `SpecStats.acceptance_rate`, whose denominator counts
proposals discarded after a rejection -- tokens that were never compared
against the target at all. That turned a single bf16 near-tie into three
apparent disagreements and sank a floor the hardware was actually clearing.
"""

from __future__ import annotations

import math

import pytest
from conftest import shape_agreement

from specdec.speculative import SpecStats


def _stats(per_iteration: list[int]) -> SpecStats:
    """A SpecStats carrying exactly the per-iteration counts given."""
    return SpecStats(
        n_proposed=len(per_iteration) * 4,
        n_accepted=sum(per_iteration),
        n_iterations=len(per_iteration),
        accepted_per_iteration=list(per_iteration),
    )


def test_full_acceptance_verifies_every_proposal():
    agreed, verified = shape_agreement(_stats([4, 4, 4]), gamma=4)
    assert (agreed, verified) == (12, 12)


def test_a_rejection_verifies_only_up_to_the_disagreement():
    """Accepting 1 of 4 means 2 positions were compared, not 4.

    The proposals at index 2 and 3 were drafted and thrown away unverified --
    they never disagreed with anything.
    """
    agreed, verified = shape_agreement(_stats([1]), gamma=4)
    assert (agreed, verified) == (1, 2)


def test_rejection_at_the_first_position():
    agreed, verified = shape_agreement(_stats([0]), gamma=4)
    assert (agreed, verified) == (0, 1)


def test_the_case_that_failed_on_the_14b():
    """The exact counts from the GPU run, as a regression anchor.

    Reported 0.932 against a 0.95 floor and failed; the honest rate over
    verified positions is 0.976. One argmax flip in 42 comparisons, which is
    squarely the bf16 near-tie behaviour the project already documented -- not
    a divergence between the two graphs.
    """
    observed = [4, 4, 4, 4, 4, 4, 4, 1, 4, 4, 4]
    stats = _stats(observed)

    agreed, verified = shape_agreement(stats, gamma=4)
    assert (agreed, verified) == (41, 42)
    assert agreed / verified == pytest.approx(0.9762, abs=1e-4)

    # ...versus what the old statistic said about the same run.
    assert stats.acceptance_rate == pytest.approx(0.9318, abs=1e-4)
    assert agreed / verified > 0.95 > stats.acceptance_rate


def test_the_bias_grows_with_gamma():
    """Why this was worth fixing rather than papering over with a lower floor.

    One flip at the same position costs more denominator the deeper the draft,
    so any fixed floor on the old statistic is really a floor on gamma too.
    """
    penalties = {}
    for gamma in (2, 4, 8):
        stats = _stats([1])
        stats.n_proposed = gamma
        agreed, verified = shape_agreement(stats, gamma)
        penalties[gamma] = agreed / verified - stats.acceptance_rate

    assert penalties[2] < penalties[4] < penalties[8]
    assert penalties[8] > 0.35


def test_no_iterations_reports_nothing_rather_than_zero():
    agreed, verified = shape_agreement(_stats([]), gamma=4)
    assert (agreed, verified) == (0, 0)
    assert math.isnan(float("nan") if not verified else agreed / verified)
