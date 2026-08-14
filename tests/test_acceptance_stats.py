"""Phase 1: rolling acceptance statistics.

Two things here matter more than the rest.

``test_control_is_blind_to_domain`` is the load-bearing one. The Phase 1
decision was that a domain tag measures but never controls; if that leaks, the
Phase 2 controller quietly becomes a per-dataset lookup table and the headline
result stops meaning what it claims to mean. A leak would not show up as a
crash, so it gets an explicit test.

The cold-start tests matter because the controller's worst decisions happen in
its first few iterations, which is exactly where a naive EMA reads far too low.
"""

from __future__ import annotations

import math

import pytest

from specdec.sampling import SamplingConfig
from specdec.speculative import SpeculativeDecoder
from specdec.stats import (
    AcceptanceEMA,
    AcceptanceTracker,
    Arm,
    ArmStats,
)

ARM_A = Arm("draft-a", 4)
ARM_B = Arm("draft-b", 4)


# --------------------------------------------------------------------------
# The estimator
# --------------------------------------------------------------------------


def test_constant_stream_reads_back_its_own_value():
    """A stream of identical counts must estimate that count from update one.

    This is what the accumulated-weight division buys. A plain EMA initialised
    at zero would read 0.3 after one update of 3.0 and take ~20 updates to
    come within a token of the truth.
    """
    ema = AcceptanceEMA(alpha=0.15)
    for n in range(1, 12):
        ema.update(3)
        assert ema.mean == pytest.approx(3.0), f"drifted after {n} updates"


def test_unobserved_ema_reports_nan_not_zero():
    """Zero accepted tokens and no evidence are different states.

    Returning 0.0 for "never tried" would make an unexplored arm look like the
    worst possible one, and the controller would never explore it.
    """
    ema = AcceptanceEMA()
    assert not ema.is_observed
    assert math.isnan(ema.mean)
    assert math.isnan(ema.variance)


def test_recent_observations_outweigh_old_ones():
    ema = AcceptanceEMA(alpha=0.3)
    for _ in range(50):
        ema.update(0)
    for _ in range(5):
        ema.update(4)
    assert ema.mean > 2.0, (
        f"a regime change of 5 iterations at alpha=0.3 should dominate, got {ema.mean:.3f}"
    )


def test_alpha_one_keeps_only_the_last_observation():
    ema = AcceptanceEMA(alpha=1.0)
    ema.update(4)
    ema.update(1)
    assert ema.mean == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.5])
def test_invalid_alpha_is_rejected(alpha):
    with pytest.raises(ValueError, match="alpha"):
        AcceptanceEMA(alpha=alpha)


def test_variance_is_zero_on_a_constant_stream_and_positive_when_bursty():
    steady = AcceptanceEMA(alpha=0.2)
    bursty = AcceptanceEMA(alpha=0.2)
    for i in range(60):
        steady.update(2)
        bursty.update(4 if i % 2 else 0)
    assert steady.variance == pytest.approx(0.0, abs=1e-9)
    assert bursty.variance > 1.0
    # Same mean, very different confidence -- which is the point of carrying it.
    assert steady.mean == pytest.approx(bursty.mean, abs=0.25)


def test_tokens_per_iteration_is_accepted_plus_one():
    """An iteration emits the accepted run plus one correction or bonus token."""
    ema = AcceptanceEMA(alpha=0.5)
    ema.update(3)
    assert ema.tokens_per_iteration == pytest.approx(4.0)


def test_seeding_from_a_prior_starts_at_the_prior():
    prior = AcceptanceEMA(alpha=0.02)
    for _ in range(40):
        prior.update(3)

    seeded = AcceptanceEMA.seeded_from(prior, alpha=0.15, observations=2)
    assert seeded.mean == pytest.approx(3.0)


def test_seeding_from_an_unobserved_prior_seeds_nothing():
    """Better cold than anchored to a fabricated zero."""
    seeded = AcceptanceEMA.seeded_from(AcceptanceEMA(), alpha=0.15)
    assert not seeded.is_observed


def test_prior_observations_are_a_real_count():
    """The knob's unit has to mean what it says, or Phase 2 cannot tune it.

    Seeding with n observations of value v must leave the estimator exactly
    where feeding a cold one n observations of v would. Without this the
    parameter is an opaque weight in units of the EMA's converged mass, where
    "0.5" reads as roughly four iterations rather than half of one.
    """
    prior = AcceptanceEMA(alpha=0.02)
    for _ in range(200):
        prior.update(3)

    seeded = AcceptanceEMA.seeded_from(prior, alpha=0.15, observations=3)
    cold = AcceptanceEMA(alpha=0.15)
    for _ in range(3):
        cold.update(3)

    assert seeded.mean == pytest.approx(cold.mean)
    assert seeded._weight == pytest.approx(cold._weight)

    # ...and the two stay in step once real observations arrive.
    seeded.update(0)
    cold.update(0)
    assert seeded.mean == pytest.approx(cold.mean)


def test_an_equal_run_of_real_observations_overturns_the_prior():
    """The prior breaks the cold-start tie; it must not anchor a moved regime."""
    prior = AcceptanceEMA(alpha=0.02)
    for _ in range(200):
        prior.update(4)

    seeded = AcceptanceEMA.seeded_from(prior, alpha=0.15, observations=2)
    for _ in range(2):
        seeded.update(0)
    assert seeded.mean < 2.0, (
        f"a prior worth 2 observations should yield to 2 real zeros, got {seeded.mean:.3f}"
    )


# --------------------------------------------------------------------------
# Exact counters
# --------------------------------------------------------------------------


def test_arm_stats_match_the_per_call_definitions():
    """ArmStats must agree with SpecStats, which the demo and profiler print."""
    stats = ArmStats()
    for n in (4, 2, 0, 3):
        stats.observe(n, gamma=4)

    assert stats.n_proposed == 16
    assert stats.n_accepted == 9
    assert stats.n_iterations == 4
    assert stats.acceptance_rate == pytest.approx(9 / 16)
    assert stats.tokens_per_iteration == pytest.approx((9 + 4) / 4)


def test_empty_arm_stats_report_nan():
    stats = ArmStats()
    assert math.isnan(stats.acceptance_rate)
    assert math.isnan(stats.tokens_per_iteration)


# --------------------------------------------------------------------------
# The control / evaluation split
# --------------------------------------------------------------------------


def test_control_is_blind_to_domain():
    """The Phase 1 decision, as an assertion.

    Two trackers see byte-identical acceptance streams and differ only in the
    domain tags attached. Every quantity the controller can reach must be
    identical between them -- otherwise the tag is influencing decisions, and
    Phase 2's result would be per-dataset tuning wearing an adaptivity label.
    """
    tagged = AcceptanceTracker()
    untagged = AcceptanceTracker()
    stream = [(ARM_A, 4), (ARM_A, 1), (ARM_B, 0), (ARM_B, 3), (ARM_A, 2)]

    for domain, tracker in (("code", tagged), (None, untagged)):
        with tracker.request(domain=domain) as scope:
            for arm, n in stream:
                scope.observe(arm, n)

    for arm in (ARM_A, ARM_B):
        assert tagged.control.estimate(arm).mean == untagged.control.estimate(arm).mean
        assert tagged.control.estimate(arm).variance == untagged.control.estimate(arm).variance
        assert tagged.control.totals(arm) == untagged.control.totals(arm)
    assert tagged.control.arms == untagged.control.arms

    # ...and the tag did reach the side that is allowed to see it.
    assert tagged.evaluation.domains == ["code"]
    assert untagged.evaluation.domains == []


def test_control_view_exposes_no_domain_surface():
    """Structural half of the same guarantee: there is no door to try.

    A future edit adding a domain-aware accessor to ControlView should fail
    here rather than silently widening what a controller can condition on.
    """
    control = AcceptanceTracker().control
    public = [name for name in dir(control) if not name.startswith("_")]
    assert not [name for name in public if "domain" in name.lower()], public


def test_evaluation_separates_domains():
    tracker = AcceptanceTracker()
    with tracker.request(domain="code") as scope:
        for _ in range(10):
            scope.observe(ARM_A, 4)
    with tracker.request(domain="chat") as scope:
        for _ in range(10):
            scope.observe(ARM_A, 1)

    code = tracker.evaluation.stats("code", ARM_A)
    chat = tracker.evaluation.stats("chat", ARM_A)
    assert code.acceptance_rate == pytest.approx(1.0)
    assert chat.acceptance_rate == pytest.approx(0.25)
    assert tracker.evaluation.domains == ["chat", "code"]

    # The pooled control estimate sees the mixture, not either regime. This is
    # exactly why an in-flight decision must read the request scope instead.
    pooled = tracker.control.totals(ARM_A)
    assert pooled.acceptance_rate == pytest.approx(0.625)


def test_evaluation_table_is_sorted_and_complete():
    tracker = AcceptanceTracker()
    for domain, arm in (("code", ARM_B), ("chat", ARM_A), ("code", ARM_A)):
        with tracker.request(domain=domain) as scope:
            scope.observe(arm, 2)

    rows = tracker.evaluation.table()
    assert [(d, a) for d, a, _ in rows] == [
        ("chat", ARM_A),
        ("code", ARM_A),
        ("code", ARM_B),
    ]
    assert tracker.evaluation.by_domain("code").keys() == {ARM_A, ARM_B}


def test_untagged_requests_still_train_the_controller():
    """A caller that supplies no label must not be invisible to the estimator."""
    tracker = AcceptanceTracker()
    with tracker.request() as scope:
        for _ in range(10):
            scope.observe(ARM_A, 3)

    assert tracker.control.estimate(ARM_A).is_observed
    assert tracker.control.totals(ARM_A).n_iterations == 10
    assert tracker.evaluation.table() == []


# --------------------------------------------------------------------------
# Two timescales
# --------------------------------------------------------------------------


def test_request_scope_tracks_the_current_regime_faster_than_the_pool():
    """The reason there are two timescales at all."""
    tracker = AcceptanceTracker(alpha_fast=0.15, alpha_slow=0.02)

    for _ in range(20):  # a long history of this arm doing well
        with tracker.request(domain="code") as scope:
            for _ in range(30):
                scope.observe(ARM_A, 4)

    with tracker.request(domain="chat") as scope:  # regime changes
        for _ in range(30):
            scope.observe(ARM_A, 0)
        fast = scope.estimate(ARM_A).mean

    slow = tracker.control.estimate(ARM_A).mean
    assert fast < 0.5, f"in-request estimate should have followed the drop, got {fast:.3f}"
    assert slow > fast, "the cross-request prior should lag, not lead"


def test_scope_warm_starts_from_the_cross_request_prior():
    """No request should be fully cold on an arm the pool already knows."""
    tracker = AcceptanceTracker()
    with tracker.request() as scope:
        for _ in range(50):
            scope.observe(ARM_A, 3)

    with tracker.request() as fresh:
        assert fresh.estimate(ARM_A).mean == pytest.approx(3.0)
        assert not fresh.estimate(ARM_B).is_observed, "an untried arm must stay unexplored"


def test_scope_keeps_arms_separate_across_a_mid_request_switch():
    """Phase 2 switches drafts within a request; the arm it left must persist."""
    tracker = AcceptanceTracker()
    with tracker.request() as scope:
        for _ in range(10):
            scope.observe(ARM_A, 4)
        for _ in range(10):
            scope.observe(ARM_B, 0)

        assert scope.estimate(ARM_A).mean > 3.0
        assert scope.estimate(ARM_B).mean < 1.0
        assert scope.arms == [ARM_A, ARM_B]
        assert scope.n_iterations == 20


def test_request_count_survives_a_failed_generation():
    tracker = AcceptanceTracker()
    with pytest.raises(RuntimeError):
        with tracker.request(domain="code") as scope:
            scope.observe(ARM_A, 2)
            raise RuntimeError("generation blew up")
    assert tracker.n_requests == 1
    assert tracker.control.totals(ARM_A).n_iterations == 1


# --------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_accepted", [-1, 5])
def test_impossible_accept_counts_are_rejected(n_accepted):
    """n_accepted is bounded by gamma; outside it means a miscounted loop."""
    tracker = AcceptanceTracker()
    with tracker.request() as scope:
        with pytest.raises(ValueError, match="n_accepted"):
            scope.observe(ARM_A, n_accepted)


# --------------------------------------------------------------------------
# Wired into the engine
# --------------------------------------------------------------------------


def test_generate_feeds_the_tracker(tiny_target, tiny_draft, tiny_prompt):
    """The counts the tracker receives must be the ones the engine recorded.

    A tracker fed from a different place in the loop than SpecStats would
    diverge silently, and every downstream number would be quietly wrong.
    """
    tracker = AcceptanceTracker()
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=3)
    result = decoder.generate(
        tiny_prompt,
        max_new_tokens=24,
        cfg=SamplingConfig(temperature=0.0),
        tracker=tracker,
        domain="code",
    )

    per_call = result.extra["stats"]
    arm = result.extra["arm"]
    assert arm == Arm(tiny_draft.name, 3)

    pooled = tracker.control.totals(arm)
    assert pooled.n_iterations == per_call.n_iterations
    assert pooled.n_accepted == per_call.n_accepted
    assert pooled.n_proposed == per_call.n_proposed
    assert pooled.acceptance_rate == pytest.approx(per_call.acceptance_rate)
    # SpecStats.mean_accepted_per_iteration is tokens per iteration, not the
    # mean accepted -- keep the two names pinned to the same value.
    assert pooled.tokens_per_iteration == pytest.approx(per_call.mean_accepted_per_iteration)

    assert tracker.evaluation.stats("code", arm).n_iterations == per_call.n_iterations
    assert tracker.n_requests == 1


def test_generate_without_a_tracker_is_unaffected(tiny_target, tiny_draft, tiny_prompt):
    """Phase 1 must be opt-in: the Phase 0 path has to produce identical tokens."""
    cfg = SamplingConfig(temperature=0.0)
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=3)

    plain = decoder.generate(tiny_prompt, max_new_tokens=24, cfg=cfg)
    tracked = decoder.generate(
        tiny_prompt, max_new_tokens=24, cfg=cfg, tracker=AcceptanceTracker(), domain="chat"
    )

    assert plain.tokens == tracked.tokens
    assert plain.extra["scope"] is None
    assert plain.extra["domain"] is None


def test_domain_does_not_change_generated_tokens(tiny_target, tiny_draft, tiny_prompt):
    """The tag is metadata. If it can reach the decode path at all, say so here."""
    cfg = SamplingConfig(temperature=0.0)
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=3)
    runs = [
        decoder.generate(
            tiny_prompt, max_new_tokens=24, cfg=cfg, tracker=AcceptanceTracker(), domain=d
        ).tokens
        for d in ("code", "chat", "summarisation", None)
    ]
    assert all(r == runs[0] for r in runs)


def test_repeated_requests_accumulate_across_calls(tiny_target, tiny_draft, tiny_prompt):
    """The point of Phase 1: statistics that outlive a single generate()."""
    tracker = AcceptanceTracker()
    decoder = SpeculativeDecoder(tiny_target, tiny_draft, gamma=3)
    cfg = SamplingConfig(temperature=0.0)

    first = decoder.generate(
        tiny_prompt, max_new_tokens=16, cfg=cfg, tracker=tracker, domain="code"
    )
    decoder.generate(tiny_prompt, max_new_tokens=16, cfg=cfg, tracker=tracker, domain="chat")

    arm = first.extra["arm"]
    assert tracker.n_requests == 2
    assert tracker.control.totals(arm).n_iterations == 2 * first.extra["stats"].n_iterations
    assert tracker.evaluation.domains == ["chat", "code"]


def test_arms_at_different_depths_do_not_pool():
    """Counts drawn at different gamma are not on the same scale."""
    tracker = AcceptanceTracker()
    shallow, deep = Arm("draft-a", 2), Arm("draft-a", 8)
    with tracker.request() as scope:
        scope.observe(shallow, 2)
        scope.observe(deep, 2)

    assert tracker.control.totals(shallow).n_proposed == 2
    assert tracker.control.totals(deep).n_proposed == 8
    assert tracker.control.arms == [shallow, deep]
