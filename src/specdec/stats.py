"""Rolling acceptance statistics (Phase 1).

What the controller reads, and what the report reads, are deliberately not the
same thing.

A request may carry a ``domain`` tag. That tag is an **evaluation key only**:
it buckets exact counters so Phase 3 can report acceptance per domain against
ground truth. The controller never sees it. :class:`AcceptanceTracker` enforces
that structurally -- the domain-keyed counters live behind
:attr:`AcceptanceTracker.evaluation`, and :attr:`AcceptanceTracker.control`
has no method that takes or returns a domain.

The reason is that the tag is a *proxy*. What determines speedup is whether
this draft is currently predicting this target well; "is this prompt code?"
merely correlates with that. Reading the tag would also collapse Phase 2 into a
per-dataset lookup table, and turn the headline result from "it adapted at
runtime" into "we tuned per dataset". Holding the tag out instead lets us ask a
strictly stronger question: did the controller rediscover the domain structure
without being handed it?

Two timescales
--------------
Domain is constant *within* a request and varies *between* them, so a single
pooled average over a mixed workload tracks the mixture rather than the request
in front of it. Hence:

* a **fast** per-request estimate (:class:`RequestScope`), which is what an
  in-flight decision should read; and
* a **slow** cross-request estimate per arm, which supplies the prior the fast
  one warm-starts from, so a request is not fully cold at token 0.

Both are exponential moving averages, and the EMA is doing the regime detection
that a domain label would otherwise do: it has no notion of a domain, only of
what has been working lately.

Why accepted-*per-iteration*
----------------------------
The tracked quantity is the number of proposals accepted in an iteration, not
the per-token acceptance rate. Two reasons:

1. It maps linearly to throughput -- an iteration emits ``n_accepted + 1``
   tokens for one target forward, so this *is* the speedup ceiling.
2. It assumes nothing about tokens accepting independently. They do not:
   PROGRESS.md §5 measured 4.13 accepted/iteration where an independence model
   predicted 3.35. A per-token Bernoulli estimator would be confidently wrong
   about its own variance in exactly this regime.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import NamedTuple

# Effective memory ~ 1/alpha iterations. A 128-token request at gamma=4 is
# roughly 30 iterations, so the fast estimator sees ~7 iterations of history --
# short enough to track a regime, long enough not to chase bursty noise. The
# slow one spans several requests on purpose. Phase 2 should tune both against
# the Phase 3 workload rather than trusting these.
DEFAULT_ALPHA_FAST = 0.15
DEFAULT_ALPHA_SLOW = 0.02

# How much the cross-request prior is worth when a request warm-starts from it,
# counted in observations: seeding with 2.0 leaves the request in the state a
# cold estimator would be in after seeing the prior's value twice. Small on
# purpose -- the prior should break the cold-start tie, not anchor a request
# whose regime has already moved.
DEFAULT_PRIOR_OBSERVATIONS = 2.0


class Arm(NamedTuple):
    """A configuration the controller can select: which draft, at what depth.

    Draft depth belongs in the key because accepted-per-iteration is bounded
    above by ``gamma``. Counts collected at different depths are not on the
    same scale, so pooling them would estimate nothing in particular.
    """

    draft: str
    gamma: int

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.draft}@γ{self.gamma}"


@dataclass
class AcceptanceEMA:
    """Recency-weighted estimate of proposals accepted per iteration.

    Carries an explicit accumulated ``weight`` alongside the running sums
    rather than dividing by a fixed constant. That does two jobs with one
    mechanism:

    * **Cold start is unbiased.** A plain EMA initialised at zero reads far too
      low for its first several updates -- precisely the regime a controller
      makes its worst decisions in. Dividing by the accumulated weight is the
      standard bias correction (Adam's ``1 - (1-a)^t``), written so it falls
      out of the same arithmetic.
    * **Warm start is just a non-zero initial weight**, so seeding from a prior
      needs no second code path. See :meth:`seeded_from`.
    """

    alpha: float = DEFAULT_ALPHA_FAST
    n_observations: int = 0
    _sum: float = 0.0
    _sq_sum: float = 0.0
    _weight: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")

    @classmethod
    def seeded_from(
        cls,
        prior: AcceptanceEMA,
        alpha: float = DEFAULT_ALPHA_FAST,
        observations: float = DEFAULT_PRIOR_OBSERVATIONS,
    ) -> AcceptanceEMA:
        """A new EMA holding ``prior``'s estimate as if it had seen it ``observations`` times.

        ``observations`` is a real count, not an opaque weight: the seeded
        estimator starts with exactly the accumulated weight a cold one reaches
        after that many updates, ``1 - (1 - alpha)^n``. That is what makes the
        knob tunable by hand -- "the prior is worth two iterations" is a claim
        someone can reason about and check, and
        ``test_prior_observations_are_a_real_count`` does check it.

        An unobserved prior seeds nothing: the result is an ordinary cold EMA
        rather than one anchored to a fabricated zero.
        """
        if observations < 0.0:
            raise ValueError(f"prior observations must be >= 0, got {observations}")
        if not prior.is_observed or observations == 0.0:
            return cls(alpha=alpha)
        weight = 1.0 - (1.0 - alpha) ** observations
        return cls(
            alpha=alpha,
            _sum=prior.mean * weight,
            _sq_sum=prior.mean_square * weight,
            _weight=weight,
        )

    @property
    def is_observed(self) -> bool:
        return self._weight > 0.0

    def update(self, n_accepted: int) -> None:
        decay = 1.0 - self.alpha
        self._sum = decay * self._sum + self.alpha * n_accepted
        self._sq_sum = decay * self._sq_sum + self.alpha * float(n_accepted) ** 2
        self._weight = decay * self._weight + self.alpha
        self.n_observations += 1

    @property
    def mean(self) -> float:
        """Recency-weighted mean proposals accepted per iteration."""
        return self._sum / self._weight if self._weight else float("nan")

    @property
    def mean_square(self) -> float:
        return self._sq_sum / self._weight if self._weight else float("nan")

    @property
    def variance(self) -> float:
        """Spread of the per-iteration count, clamped against float noise.

        This is the *marginal* variance of the count. It makes no independence
        assumption, so under bursty acceptance it reads honestly high rather
        than reporting the falsely tight interval a Bernoulli model would.
        """
        if not self.is_observed:
            return float("nan")
        return max(0.0, self.mean_square - self.mean**2)

    @property
    def tokens_per_iteration(self) -> float:
        """Tokens emitted per target forward: the accepted run, plus one.

        An iteration always commits ``n_accepted + 1`` tokens -- a correction
        on rejection, or the bonus token when everything was accepted. This is
        the quantity to compare arms on, since it is proportional to
        throughput for a fixed target cost.
        """
        return self.mean + 1.0


@dataclass
class ArmStats:
    """Exact cumulative counters for one arm.

    :class:`~specdec.speculative.SpecStats` without its per-iteration list:
    same quantities, but this one lives for the whole process, so it must not
    grow with the token count.
    """

    n_proposed: int = 0
    n_accepted: int = 0
    n_iterations: int = 0

    def observe(self, n_accepted: int, gamma: int) -> None:
        self.n_proposed += gamma
        self.n_accepted += n_accepted
        self.n_iterations += 1

    def merge(self, other: ArmStats) -> None:
        self.n_proposed += other.n_proposed
        self.n_accepted += other.n_accepted
        self.n_iterations += other.n_iterations

    @property
    def acceptance_rate(self) -> float:
        """Fraction of drafted tokens the target accepted."""
        return self.n_accepted / self.n_proposed if self.n_proposed else float("nan")

    @property
    def tokens_per_iteration(self) -> float:
        """Tokens emitted per target forward pass, i.e. the speedup ceiling."""
        if not self.n_iterations:
            return float("nan")
        return (self.n_accepted + self.n_iterations) / self.n_iterations


class ControlView:
    """The only acceptance surface the runtime controller is allowed to read.

    Every method here is keyed by :class:`Arm` and nothing else. There is no
    overload taking a domain, and no accessor that reaches the domain-keyed
    counters -- that is the enforcement of the Phase 1 decision, and
    ``test_control_is_blind_to_domain`` holds it to it.
    """

    def __init__(self, alpha: float) -> None:
        self._alpha = alpha
        self._ema: dict[Arm, AcceptanceEMA] = {}
        self._totals: dict[Arm, ArmStats] = {}

    def observe(self, arm: Arm, n_accepted: int) -> None:
        ema = self._ema.get(arm)
        if ema is None:
            ema = self._ema[arm] = AcceptanceEMA(alpha=self._alpha)
        ema.update(n_accepted)
        self._totals.setdefault(arm, ArmStats()).observe(n_accepted, arm.gamma)

    def estimate(self, arm: Arm) -> AcceptanceEMA:
        """The slow cross-request estimate for ``arm``.

        Returns an unobserved EMA for an arm never tried, rather than raising:
        "no evidence" is a state the controller has to handle anyway on its
        first encounter with any arm, and ``is_observed`` says so explicitly.
        """
        return self._ema.get(arm, AcceptanceEMA(alpha=self._alpha))

    def totals(self, arm: Arm) -> ArmStats:
        """Undecayed lifetime counters for ``arm``."""
        return self._totals.get(arm, ArmStats())

    @property
    def arms(self) -> list[Arm]:
        """Every arm observed so far, in a stable order."""
        return sorted(self._ema, key=lambda a: (a.draft, a.gamma))


class EvaluationView:
    """Domain-keyed exact counters, for the report -- never for a decision.

    Held out from the controller on purpose (see the module docstring), which
    is what lets Phase 3 ask whether the controller found the domain structure
    on its own instead of assuming it did.
    """

    def __init__(self) -> None:
        self._by_domain: dict[tuple[str, Arm], ArmStats] = {}

    def observe(self, domain: str, arm: Arm, n_accepted: int) -> None:
        key = (domain, arm)
        self._by_domain.setdefault(key, ArmStats()).observe(n_accepted, arm.gamma)

    def stats(self, domain: str, arm: Arm) -> ArmStats:
        return self._by_domain.get((domain, arm), ArmStats())

    @property
    def domains(self) -> list[str]:
        return sorted({domain for domain, _ in self._by_domain})

    def by_domain(self, domain: str) -> dict[Arm, ArmStats]:
        return {
            arm: stats for (d, arm), stats in self._by_domain.items() if d == domain
        }

    def table(self) -> list[tuple[str, Arm, ArmStats]]:
        """Flat rows, sorted, for printing or writing to the benchmark report."""
        return [
            (domain, arm, self._by_domain[(domain, arm)])
            for domain, arm in sorted(
                self._by_domain, key=lambda k: (k[0], k[1].draft, k[1].gamma)
            )
        ]


@dataclass
class RequestScope:
    """Fast, per-request acceptance estimates.

    This is the estimate an in-flight decision should read. The cross-request
    view in :class:`ControlView` averages over whatever mixture of domains the
    workload happened to contain; within one request the regime is fixed, and
    this tracks that regime.

    Keyed per arm rather than fixed to one, because Phase 2 switches drafts
    *during* a request -- the evidence for the arm it left has to survive
    coming back to it.
    """

    alpha: float = DEFAULT_ALPHA_FAST
    prior_observations: float = DEFAULT_PRIOR_OBSERVATIONS
    domain: str | None = None
    _ema: dict[Arm, AcceptanceEMA] = field(default_factory=dict)
    _totals: dict[Arm, ArmStats] = field(default_factory=dict)
    _prior: ControlView | None = None
    _evaluation: EvaluationView | None = None

    def observe(self, arm: Arm, n_accepted: int) -> None:
        """Record one speculative iteration.

        Updates the fast per-request estimate, the slow cross-request one, and
        -- only if a domain was supplied -- the held-out evaluation counters.
        """
        if not 0 <= n_accepted <= arm.gamma:
            raise ValueError(
                f"n_accepted must be in [0, {arm.gamma}] for {arm}, got {n_accepted}"
            )
        ema = self._ema.get(arm)
        if ema is None:
            ema = self._ema[arm] = self._seeded(arm)
        ema.update(n_accepted)
        self._totals.setdefault(arm, ArmStats()).observe(n_accepted, arm.gamma)

        if self._prior is not None:
            self._prior.observe(arm, n_accepted)
        if self._evaluation is not None and self.domain is not None:
            self._evaluation.observe(self.domain, arm, n_accepted)

    def _seeded(self, arm: Arm) -> AcceptanceEMA:
        """A fresh fast estimator for ``arm``, warm-started from the slow one."""
        prior = (
            self._prior.estimate(arm)
            if self._prior is not None
            else AcceptanceEMA(alpha=self.alpha)
        )
        return AcceptanceEMA.seeded_from(
            prior, alpha=self.alpha, observations=self.prior_observations
        )

    def estimate(self, arm: Arm) -> AcceptanceEMA:
        """This request's fast estimate for ``arm``, warm-started from the prior.

        An arm this request has not yet used reads through to a seeded copy of
        the prior, so a controller comparing arms sees a usable number for the
        ones it has not tried here rather than a hole.
        """
        ema = self._ema.get(arm)
        return ema if ema is not None else self._seeded(arm)

    def totals(self, arm: Arm) -> ArmStats:
        return self._totals.get(arm, ArmStats())

    @property
    def arms(self) -> list[Arm]:
        return sorted(self._ema, key=lambda a: (a.draft, a.gamma))

    @property
    def n_iterations(self) -> int:
        return sum(s.n_iterations for s in self._totals.values())


class AcceptanceTracker:
    """Aggregates acceptance across requests, on two timescales.

    Usage mirrors the shape of a serving loop: open a scope per request,
    observe once per speculative iteration, and read estimates from the scope
    while it is open.

        tracker = AcceptanceTracker()
        with tracker.request(domain="code") as scope:
            scope.observe(Arm("qwen2.5-0.5b", 4), n_accepted=3)
            scope.estimate(Arm("qwen2.5-0.5b", 4)).tokens_per_iteration

    ``domain`` is optional and never reaches :attr:`control`.
    """

    def __init__(
        self,
        alpha_fast: float = DEFAULT_ALPHA_FAST,
        alpha_slow: float = DEFAULT_ALPHA_SLOW,
        prior_observations: float = DEFAULT_PRIOR_OBSERVATIONS,
    ) -> None:
        self.alpha_fast = alpha_fast
        self.alpha_slow = alpha_slow
        self.prior_observations = prior_observations
        self._control = ControlView(alpha_slow)
        self._evaluation = EvaluationView()
        self._n_requests = 0

    @property
    def control(self) -> ControlView:
        """Arm-keyed estimates. The controller's entire input."""
        return self._control

    @property
    def evaluation(self) -> EvaluationView:
        """Domain-keyed exact counters. Reporting only."""
        return self._evaluation

    @property
    def n_requests(self) -> int:
        return self._n_requests

    def new_scope(self, domain: str | None = None) -> RequestScope:
        """A request scope wired to this tracker.

        The scope pushes into the tracker as it observes, so it holds no state
        that has to be flushed and there is nothing to close. :meth:`request`
        is the same thing with ``with``-block sugar.

        Counts the request here rather than on completion, so a generation that
        raises partway still registers as attempted.
        """
        self._n_requests += 1
        return RequestScope(
            alpha=self.alpha_fast,
            prior_observations=self.prior_observations,
            domain=domain,
            _prior=self._control,
            _evaluation=self._evaluation,
        )

    @contextmanager
    def request(self, domain: str | None = None) -> Iterator[RequestScope]:
        """Scope one request. ``domain``, if given, is recorded for the report only."""
        yield self.new_scope(domain)
