"""Phase 2: choosing draft depth at runtime.

Why depth and not draft
-----------------------
The brief frames this phase as switching between draft *models*. Measurement
said otherwise (README, "Do the drafts separate by domain?"): across code, chat
and summarisation the same draft wins acceptance everywhere and the same other
one wins throughput everywhere, at every depth tried. Draft identity is a flat
axis on this pool. Draft *depth* is not -- the 0.5B runs 2.23x at ``γ=4`` and
2.60x at ``γ=8`` on code, while on summarisation the same change takes it from
1.41x down to 1.13x, and takes the Coder draft below 1.0x, i.e. slower than not
speculating at all.

So this controller selects ``γ`` with the draft fixed. Choosing wrongly here
does not merely forfeit speedup, it can lose to the baseline, which is a
sharper reason to adapt than the original one.

Why it measures instead of predicting
-------------------------------------
Acceptance at the current depth does not reliably give throughput at another
depth. The standard cost model assumes acceptances are independent; ours are
not. It predicted 1.89x for the 0.5B where 2.25x was measured, because
acceptance arrives in bursts (PROGRESS §5). Rather than extrapolate through a
model already known to be wrong in this regime, the controller **tries** other
depths and measures what happens.

Episodes, and why timing is not per-iteration
---------------------------------------------
Ranking depths by throughput needs wall-clock time, but timing each iteration
means a device sync each iteration -- precisely the per-step overhead Phase 0.5
went to some trouble to remove.

So the controller runs in **episodes**: it holds a depth for at least ``dwell``
iterations, and the caller times the episode as a whole. One sync per episode
instead of one per iteration, amortised over ~16 iterations, and the minimum
dwell time the anti-thrashing rule needs falls out of the same structure rather
than being bolted on.

Not oscillating
---------------
Two mechanisms, because they stop different failures:

* **dwell** -- a depth is held for a minimum number of iterations, so the
  controller cannot flap between depths on a couple of noisy iterations.
* **margin** -- a challenger must beat the incumbent by a relative margin to
  displace it, so two near-equal depths do not trade places indefinitely. An
  EMA alone damps noise but does not prevent this slow oscillation, which is
  the failure the brief warns about.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .stats import AcceptanceEMA

# A depth is held this many iterations before it can be displaced. Long enough
# that the episode's throughput is not dominated by one bursty stretch, short
# enough to react well within a 128-token request (~30 iterations at γ=4).
DEFAULT_DWELL = 16

# A challenger must be this much faster, relatively, to take over. Set well
# above run-to-run noise but far below the gaps actually measured between good
# and bad depths (2.60x vs 1.13x), so real differences still trigger a switch.
DEFAULT_MARGIN = 0.05

# Episodes between forced exploration. Every depth is tried once first; after
# that the controller re-checks a non-incumbent this often, because the best
# depth is a property of the current workload and the workload changes.
DEFAULT_EXPLORE_EVERY = 8

# Throughput EMA decay. Episodes are the unit here, not iterations, and there
# are far fewer of them, so this is much less aggressive than the per-iteration
# smoothing in stats.py.
DEFAULT_ALPHA = 0.3


@dataclass
class DepthController:
    """Selects draft depth from measured throughput, with hysteresis.

    The controller never sees a domain label, by the same design decision that
    governs :mod:`specdec.stats`: it reacts to what is working now rather than
    to what something claims the request is. A domain tag rides along for the
    report only.

    Args:
        depths: candidate ``γ`` values. **Every one must be compiled before
            use** -- :meth:`SpeculativeDecoder.generate` raises rather than
            silently falling back to eager, which would show up as a mysterious
            slowdown instead of an error.
        dwell: minimum iterations at a depth before it can be displaced.
        margin: relative improvement a challenger needs to take over.
        explore_every: episodes between forced exploration of a non-incumbent.
        alpha: EMA decay over per-episode throughput.
    """

    depths: tuple[int, ...]
    dwell: int = DEFAULT_DWELL
    margin: float = DEFAULT_MARGIN
    explore_every: int = DEFAULT_EXPLORE_EVERY
    alpha: float = DEFAULT_ALPHA

    # `_preferred` is the belief -- the depth exploitation currently favours.
    # `_current` is what is actually running, which differs from it only while
    # probing an alternative. Keeping them apart is what makes stability
    # measurable: thrashing is an unstable *belief*, whereas a probe is a
    # deliberate excursion. Counting probes as switches would report a
    # controller that is working as one that is thrashing.
    _preferred: int = field(default=0, init=False)
    _current: int = field(default=0, init=False)
    _iters_at_current: int = field(default=0, init=False)
    _episodes: int = field(default=0, init=False)
    _since_explore: int = field(default=0, init=False)
    _exploring: bool = field(default=False, init=False)
    _explorations: int = field(default=0, init=False)
    # Throughput in tokens/second, per depth. Reusing AcceptanceEMA because the
    # estimator is the quantity-agnostic part -- accumulated weight, unbiased
    # cold start, honest variance -- and all of that applies here unchanged.
    _tps: dict[int, AcceptanceEMA] = field(default_factory=dict, init=False)
    _switches: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not self.depths:
            raise ValueError("need at least one candidate depth")
        if any(g < 1 for g in self.depths):
            raise ValueError(f"depths must all be >= 1, got {self.depths}")
        if self.dwell < 1:
            raise ValueError(f"dwell must be >= 1, got {self.dwell}")
        if self.margin < 0.0:
            raise ValueError(f"margin must be >= 0, got {self.margin}")
        self.depths = tuple(sorted(set(self.depths)))
        self._preferred = self._current = self.depths[0]
        self._tps = {g: AcceptanceEMA(alpha=self.alpha) for g in self.depths}

    # -- what the decode loop asks -------------------------------------------

    @property
    def depth(self) -> int:
        """The depth to use for the next iteration."""
        return self._current

    @property
    def episode_done(self) -> bool:
        """True once the current depth has been held for its full dwell."""
        return self._iters_at_current >= self.dwell

    def note_iteration(self) -> None:
        """One speculative iteration completed at the current depth."""
        self._iters_at_current += 1

    # -- what the decode loop reports back ------------------------------------

    def end_episode(self, tokens: int, seconds: float) -> int:
        """Record an episode's measured throughput and choose the next depth.

        Args:
            tokens: tokens committed during the episode.
            seconds: wall time it took, measured once around the whole episode.

        Returns:
            The depth to use next. May be the same one.
        """
        if seconds > 0 and tokens > 0:
            self._tps[self._current].update(tokens / seconds)
        self._episodes += 1
        self._iters_at_current = 0

        # Belief first: given everything measured so far, which depth is best?
        # This is the decision hysteresis guards, and the one whose instability
        # would constitute thrashing.
        preferred = self._best_by_margin()
        if preferred != self._preferred:
            self._switches += 1
            self._preferred = preferred

        # Then what to actually run: usually the preference, occasionally a
        # probe of something else.
        probe = self._probe()
        self._exploring = probe is not None
        if probe is not None:
            self._explorations += 1
        self._current = probe if probe is not None else self._preferred
        return self._current

    def _best_by_margin(self) -> int:
        """The preferred depth, changed only by a clear win.

        Near-ties keep the incumbent. An EMA damps noise but does not stop two
        genuinely equivalent depths trading places forever; the margin does.
        """
        incumbent = self._tps[self._preferred].mean
        if incumbent != incumbent:  # NaN: the preference has never been measured
            return self._preferred
        best, best_tps = self._preferred, incumbent
        for g in self.depths:
            tps = self._tps[g].mean
            if tps == tps and tps > best_tps:
                best, best_tps = g, tps
        if best != self._preferred and best_tps > incumbent * (1.0 + self.margin):
            return best
        return self._preferred

    def _probe(self) -> int | None:
        """A depth to try instead of the preference, or None to exploit."""
        # Everything gets measured once. An unmeasured depth must not lose by
        # default -- having no evidence is not the same as having bad evidence.
        unmeasured = [g for g in self.depths if not self._tps[g].is_observed]
        if unmeasured:
            self._since_explore = 0
            return unmeasured[0]

        # Then re-probe periodically. Without this the alternatives' estimates
        # freeze at whatever they were when the controller settled, and it can
        # never notice the workload moving underneath it. That also means a
        # controller with exploration disabled is stable for an uninteresting
        # reason: it has no new information to react to.
        self._since_explore += 1
        if self._since_explore < self.explore_every:
            return None
        self._since_explore = 0
        others = [g for g in self.depths if g != self._preferred]
        if not others:
            return None
        return min(others, key=lambda g: self._tps[g].n_observations)

    # -- introspection, for tests and reporting -------------------------------

    @property
    def is_exploring(self) -> bool:
        """Whether the depth now current is a probe rather than the preference."""
        return self._exploring

    @property
    def preferred(self) -> int:
        """The depth exploitation currently favours, ignoring any probe in flight."""
        return self._preferred

    @property
    def n_switches(self) -> int:
        """Changes of *preference* -- the number to judge stability by.

        Deliberately excludes probes. A probe moves the running depth on
        purpose and moves back; counting those would make a healthy controller
        look like a thrashing one, at a rate set by ``explore_every``.
        """
        return self._switches

    @property
    def n_explorations(self) -> int:
        return self._explorations

    @property
    def n_episodes(self) -> int:
        return self._episodes

    def throughput(self, depth: int) -> AcceptanceEMA:
        """Measured tokens/second for ``depth``; unobserved if never tried."""
        return self._tps.get(depth, AcceptanceEMA(alpha=self.alpha))

    def table(self) -> list[tuple[int, float, int]]:
        """``(depth, tokens_per_second, episodes)`` for every candidate."""
        return [
            (g, self._tps[g].mean, self._tps[g].n_observations) for g in self.depths
        ]
