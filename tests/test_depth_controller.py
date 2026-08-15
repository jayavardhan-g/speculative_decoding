"""Phase 2: the depth controller.

The brief sets one explicit bar for this phase -- switching logic that is
"integrated and stable (no oscillation) on a mixed synthetic workload" -- so
that is tested directly rather than inferred from the parts.

Everything here drives the controller through its episode interface with
synthetic throughput, no models involved. That is deliberate: the questions
worth asking of a controller are about convergence and stability over hundreds
of episodes, and a 14B gives you a handful per minute.

Correctness of *generation* under a varying depth is covered separately, in
test_engine_correctness.py -- the property that matters there is that changing
gamma mid-request cannot change what is emitted.
"""

from __future__ import annotations

import pytest

from specdec.controller import DepthController

DEPTHS = (2, 4, 8)


def drive(ctrl, tps_for, episodes, tokens=64):
    """Run the controller through episodes against a throughput function.

    ``tps_for(depth, episode) -> tokens/second``. Returns the depth used in
    each episode, in order.
    """
    used = []
    for ep in range(episodes):
        d = ctrl.depth
        used.append(d)
        tps = tps_for(d, ep)
        ctrl.end_episode(tokens, tokens / tps)
    return used


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------


def test_depths_are_sorted_and_deduplicated():
    ctrl = DepthController(depths=(8, 2, 4, 4))
    assert ctrl.depths == (2, 4, 8)
    assert ctrl.depth == 2


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"depths": ()}, "at least one"),
        ({"depths": (0, 4)}, "depths"),
        ({"depths": (4,), "dwell": 0}, "dwell"),
        ({"depths": (4,), "margin": -0.1}, "margin"),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DepthController(**kwargs)


# --------------------------------------------------------------------------
# Dwell
# --------------------------------------------------------------------------


def test_depth_is_held_for_the_full_dwell():
    """The controller must not react before it has an episode's evidence."""
    ctrl = DepthController(depths=DEPTHS, dwell=16)
    for i in range(15):
        assert not ctrl.episode_done, f"episode ended early at iteration {i}"
        ctrl.note_iteration()
    ctrl.note_iteration()
    assert ctrl.episode_done


def test_depth_does_not_change_within_an_episode():
    ctrl = DepthController(depths=DEPTHS, dwell=8)
    start = ctrl.depth
    for _ in range(7):
        ctrl.note_iteration()
        assert ctrl.depth == start


# --------------------------------------------------------------------------
# Exploration
# --------------------------------------------------------------------------


def test_every_depth_is_tried_before_any_is_preferred():
    """An unmeasured depth must not look bad merely for being unmeasured."""
    ctrl = DepthController(depths=DEPTHS)
    # Make the first depth look wonderful; it still must not be locked onto.
    used = drive(ctrl, lambda d, ep: 100.0 if d == 2 else 10.0, episodes=3)
    assert set(used) == set(DEPTHS), f"only tried {sorted(set(used))}"


def test_exploration_recurs_after_convergence():
    """The best depth is a property of the workload, and workloads move."""
    ctrl = DepthController(depths=DEPTHS, explore_every=5)
    used = drive(ctrl, lambda d, ep: {2: 10.0, 4: 50.0, 8: 20.0}[d], episodes=40)
    settled = used[len(DEPTHS):]
    assert set(settled) != {4}, "controller never re-explored after settling"
    assert settled.count(4) > len(settled) / 2, (
        f"should mostly exploit the best depth, used it {settled.count(4)}/{len(settled)}"
    )


# --------------------------------------------------------------------------
# Convergence
# --------------------------------------------------------------------------


@pytest.mark.parametrize("best", [2, 4, 8])
def test_converges_to_whichever_depth_is_fastest(best):
    ctrl = DepthController(depths=DEPTHS, explore_every=1000)
    drive(ctrl, lambda d, ep: 50.0 if d == best else 10.0, episodes=30)
    assert ctrl.depth == best


def test_tracks_the_measured_throughput_it_saw():
    ctrl = DepthController(depths=(4,), alpha=1.0)
    ctrl.end_episode(tokens=100, seconds=2.0)
    assert ctrl.throughput(4).mean == pytest.approx(50.0)


def test_a_zero_length_episode_is_ignored_rather_than_dividing_by_zero():
    ctrl = DepthController(depths=(4,))
    ctrl.end_episode(tokens=0, seconds=0.0)
    assert not ctrl.throughput(4).is_observed


# --------------------------------------------------------------------------
# The brief's bar: no oscillation
# --------------------------------------------------------------------------


def test_near_equal_depths_do_not_cause_thrashing():
    """The failure the margin exists to prevent.

    Two depths within noise of each other must not trade places indefinitely.

    Exploration is left **on**. With it disabled the alternatives' estimates
    freeze the moment the controller settles, so it cannot thrash for a reason
    that has nothing to do with hysteresis -- an earlier version of this test
    made exactly that mistake and passed without exercising the margin at all.
    """
    import random

    rng = random.Random(0)
    ctrl = DepthController(depths=(4, 8), dwell=16, margin=0.05, explore_every=4)
    # Identical true throughput, 2% observation noise -- well inside the margin.
    drive(ctrl, lambda d, ep: 50.0 * (1.0 + rng.uniform(-0.02, 0.02)), episodes=200)
    assert ctrl.n_explorations > 20, "exploration was not actually exercised"
    assert ctrl.n_switches <= 4, (
        f"thrashed between two equivalent depths: {ctrl.n_switches} preference changes "
        f"in 200 episodes ({ctrl.n_explorations} probes)"
    )


def test_mixed_workload_is_stable_and_still_responsive():
    """The brief's acceptance criterion, as one test.

    A workload that alternates between two regimes in long stretches -- code
    wanting deep drafting, chat wanting shallow -- must be followed, but must
    not produce a switch per episode.
    """
    import random

    rng = random.Random(7)

    def tps(d, ep):
        deep_regime = (ep // 40) % 2 == 0
        ideal = 8 if deep_regime else 2
        base = 50.0 if d == ideal else 25.0
        return base * (1.0 + rng.uniform(-0.03, 0.03))

    ctrl = DepthController(depths=DEPTHS, dwell=16, margin=0.05, explore_every=8)
    used = drive(ctrl, tps, episodes=240)

    # The workload genuinely flips 6 times, so a few preference changes per
    # flip is tracking. Dozens would be thrashing. Probes are excluded from
    # this count on purpose -- they are deliberate and happen every 8 episodes.
    assert ctrl.n_switches <= 20, (
        f"{ctrl.n_switches} preference changes across 6 regime flips is thrashing, "
        f"not tracking ({ctrl.n_explorations} probes)"
    )
    # ...and it did actually follow the workload rather than sitting still.
    first_regime = used[10:40]
    second_regime = used[50:80]
    assert first_regime.count(8) > first_regime.count(2), "did not favour deep in the deep regime"
    assert second_regime.count(2) > second_regime.count(8), (
        "did not favour shallow in the shallow regime"
    )


def test_a_decisive_improvement_still_switches_promptly():
    """Hysteresis must damp noise without deafening the controller."""
    ctrl = DepthController(depths=(4, 8), dwell=16, margin=0.05, explore_every=4)
    # 4 is better, then abruptly much worse -- a regime change, not noise.
    drive(ctrl, lambda d, ep: 50.0 if d == 4 else 20.0, episodes=12)
    assert ctrl.depth == 4

    used = drive(ctrl, lambda d, ep: 5.0 if d == 4 else 60.0, episodes=20)
    assert ctrl.depth == 8, f"failed to follow a 10x regime change; used {used}"


def test_margin_is_what_prevents_the_switch():
    """Pin the mechanism, not just the symptom: without a margin it should thrash.

    Exploration must be on for this to mean anything -- both depths need their
    estimates refreshed, or neither can overtake the other and any margin
    "works".
    """
    import random

    def run(margin):
        rng = random.Random(3)
        ctrl = DepthController(depths=(4, 8), dwell=4, margin=margin, explore_every=2)
        drive(ctrl, lambda d, ep: 50.0 * (1.0 + rng.uniform(-0.05, 0.05)), episodes=200)
        return ctrl.n_switches

    unguarded, guarded = run(0.0), run(0.10)
    assert unguarded > guarded, (
        f"margin=0 gave {unguarded} preference changes and margin=0.10 gave {guarded}; "
        "the margin is not the thing keeping the controller stable"
    )


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def test_table_reports_every_candidate_with_its_evidence():
    ctrl = DepthController(depths=DEPTHS, explore_every=1000)
    drive(ctrl, lambda d, ep: {2: 10.0, 4: 50.0, 8: 20.0}[d], episodes=20)

    rows = ctrl.table()
    assert [d for d, _, _ in rows] == list(DEPTHS)
    by_depth = {d: (tps, n) for d, tps, n in rows}
    assert by_depth[4][0] > by_depth[8][0] > by_depth[2][0]
    assert all(n >= 1 for _, n in by_depth.values()), "a depth was reported without evidence"
    assert ctrl.n_episodes == 20
