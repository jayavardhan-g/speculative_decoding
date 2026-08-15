"""Fixed-draft speculative decoding.

Implements the accept/reject scheme of Leviathan et al., "Fast Inference from
Transformers via Speculative Decoding" (2023), equivalently Chen et al.,
"Accelerating Large Language Model Decoding with Speculative Sampling" (2023).

Why it preserves the output distribution
----------------------------------------
At one position let ``p`` be the target's next-token distribution and ``q`` the
draft's.  Draw ``x ~ q`` and accept it with probability ``min(1, p(x)/q(x))``;
on rejection emit a fresh draw from the residual ``(p - q)_+ / |(p - q)_+|``.
The token finally emitted is then distributed exactly as ``p``:

    P(emit x) = q(x) * min(1, p(x)/q(x))          # accepted
              + P(reject) * (p(x) - q(x))_+ / Z   # resampled

    q(x) * min(1, p(x)/q(x)) = min(q(x), p(x))
    P(reject) = 1 - sum_y min(q(y), p(y)) = sum_y (p(y) - q(y))_+ = Z

    => P(emit x) = min(p(x), q(x)) + (p(x) - q(x))_+ = p(x)   ∎

The argument holds for *any* ``q``, which is why a bad draft costs speed but
never correctness.  It chains across the k drafted positions because each
position is only reached when every earlier one was accepted, and the target
distribution at that position is conditioned on exactly the accepted prefix.

The one thing that can silently break it is ``p`` not being the distribution
the target would actually have sampled from -- a different temperature, a
missing top-p warper, a truncated vocabulary.  That is why ``p`` and the
baseline both come from :func:`specdec.sampling.logits_to_probs`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .baseline import GenerationResult
from .cache_utils import CachePool, cache_length, crop_cache, forward_with_cache
from .compile_utils import compile_decode
from .models import LoadedModel
from .sampling import (
    SamplingConfig,
    align_vocab,
    logits_to_probs,
    sample_from_probs,
    uniform_scalar,
)
from .controller import DepthController
from .stats import AcceptanceTracker, Arm


@dataclass
class SpecStats:
    """Acceptance bookkeeping for one generate() call.

    Phase 1 will aggregate these across requests; here they are per-call.
    """

    n_proposed: int = 0
    n_accepted: int = 0
    n_iterations: int = 0
    accepted_per_iteration: list[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.accepted_per_iteration is None:
            self.accepted_per_iteration = []

    @property
    def acceptance_rate(self) -> float:
        """Fraction of drafted tokens the target accepted."""
        return self.n_accepted / self.n_proposed if self.n_proposed else float("nan")

    @property
    def mean_accepted_per_iteration(self) -> float:
        """Average tokens emitted per target forward pass, i.e. the speedup ceiling."""
        if not self.n_iterations:
            return float("nan")
        return (self.n_accepted + self.n_iterations) / self.n_iterations


def verify_and_correct(
    draft_tokens: torch.Tensor,
    q_probs: torch.Tensor,
    p_probs: torch.Tensor,
    cfg: SamplingConfig,
    generator: torch.Generator | None = None,
) -> tuple[int, torch.Tensor]:
    """The accept/reject kernel. Pure function of the distributions -- no models.

    Args:
        draft_tokens: ``(k,)`` token ids proposed by the draft.
        q_probs: ``(k, V)`` draft distribution at each drafted position.
        p_probs: ``(k + 1, V)`` target distribution at each drafted position,
            plus one extra row for the bonus token available when all ``k``
            proposals are accepted.
        cfg: sampling config; only ``is_greedy`` is consulted here.
        generator: RNG for the acceptance coin flips and residual draws.

    Returns:
        ``(n_accepted, next_token)`` where ``n_accepted`` in ``[0, k]`` counts
        leading proposals that survived, and ``next_token`` is the one extra
        token emitted after them (a correction on rejection, or the bonus token
        when everything was accepted). So this always emits
        ``n_accepted + 1`` tokens.
    """
    k = int(draft_tokens.numel())
    if q_probs.shape[0] != k or p_probs.shape[0] != k + 1:
        raise ValueError(
            f"shape mismatch: k={k}, q={tuple(q_probs.shape)}, p={tuple(p_probs.shape)}"
        )

    for i in range(k):
        x = draft_tokens[i]
        p_i, q_i = p_probs[i], q_probs[i]

        if cfg.is_greedy:
            # p is a point mass at argmax, so the general rule below degenerates
            # to exact agreement: accept iff the draft guessed the target's
            # argmax, else emit that argmax. Special-cased for clarity and to
            # avoid burning entropy on a coin flip whose outcome is determined.
            target_token = p_i.argmax()
            if bool(x == target_token):
                continue
            return i, target_token

        acceptance_prob = min(1.0, float(p_i[x]) / float(q_i[x]))
        if uniform_scalar(generator, p_probs.device) < acceptance_prob:
            continue

        residual = torch.clamp(p_i - q_i, min=0.0)
        total = residual.sum()
        if bool(total <= 0):
            # Unreachable in exact arithmetic: sum (p-q)_+ == 0 implies p == q,
            # which would have accepted with probability 1. Only float noise can
            # land here, and p is the right answer in that limit.
            residual, total = p_i, p_i.sum()
        return i, sample_from_probs(residual / total, generator)

    # Every proposal accepted: the verification pass already gave us the target
    # distribution one position further along, so we get a token for free.
    return k, sample_from_probs(p_probs[k], generator)


class SpeculativeDecoder:
    """Speculative decoding with a single fixed draft model (Phase 0).

    Batch size is fixed at 1. That is a deliberate Phase 0 simplification:
    continuous batching interacts with per-request draft selection in ways that
    are much easier to get right once the single-stream algorithm is proven
    correct.
    """

    def __init__(
        self,
        target: LoadedModel,
        draft: LoadedModel,
        gamma: int = 4,
        eos_token_ids: set[int] | None = None,
        caches: CachePool | None = None,
    ) -> None:
        if gamma < 1:
            raise ValueError(f"gamma (draft depth) must be >= 1, got {gamma}")
        self.target = target
        self.draft = draft
        self.gamma = gamma
        self.eos_token_ids = eos_token_ids or set()
        # Share one cache per model across every decoder built on it, so that
        # switching drafts does not disturb the target's cache (or its captured
        # graphs). Defaults to a private pool of plain DynamicCaches.
        self.caches = caches if caches is not None else CachePool()
        # Canonical token id space: the *narrowest* embedding in the pair. Any
        # id the target emits is fed back into the draft on the next iteration,
        # so the target must not be able to emit an id the draft has no
        # embedding row for. See sampling.align_vocab.
        self.vocab_size = min(target.vocab_size, draft.vocab_size)

    @property
    def decode_shapes(self) -> dict[str, frozenset[int]]:
        """Input lengths each model sees during decoding, target and draft.

        The loop is arranged so these are a small fixed set rather than
        whatever the arithmetic happens to produce, which is what makes the
        steps capturable as CUDA graphs:

        * **target, ``gamma + 1``** -- verification always feeds the last
          committed token plus every proposal. It is the last committed token
          rather than the next one because the target's cache is deliberately
          left one position short: row 0 of the result is then the target's
          distribution at the first drafted position.
        * **draft, 1** -- one token per proposal, and one to re-enter the loop
          on after a rejection.
        * **draft, 2** -- the exception. When all ``gamma`` proposals are
          accepted, the draft never ran a forward over the last of them, so it
          re-enters two tokens behind and has to catch up.

        Prefill is deliberately absent: its length is whatever the prompt is,
        so it stays eager.
        """
        return {"target": frozenset({self.gamma + 1}), "draft": frozenset({1, 2})}

    def compile(
        self,
        mode: str = "reduce-overhead",
        include_baseline: bool = True,
        depths: tuple[int, ...] | None = None,
    ) -> None:
        """Capture the fixed-shape decode steps for both models.

        Args:
            mode: passed through to ``torch.compile``. See
                :func:`specdec.compile_utils.compile_decode`.
            include_baseline: also capture the target at length 1, which is the
                shape plain target-only decoding uses. On by default because
                the comparison is only fair if both sides get the same
                treatment -- a compiled speculative run measured against an
                uncompiled baseline would show a speedup that is entirely the
                compiler's.
            depths: extra draft depths to capture, beyond ``self.gamma``. Pass
                a :class:`~specdec.controller.DepthController`'s ``depths``
                here: it may select any of them mid-request, and a width it
                picks but that was never captured runs eager, which shows up
                as an unexplained slowdown rather than an error. Capturing a
                width that never gets used only costs compile time.

        Compilation is lazy: the first call at each shape pays it. Use
        :func:`specdec.compile_utils.warmup_decode`, or simply generate a few
        tokens, before timing anything.
        """
        if self.caches.max_length is None:
            raise ValueError(
                "CUDA graph capture needs static K/V addresses; build the decoder with "
                "caches=CachePool(max_length=...) rather than the default dynamic pool"
            )
        target_shapes = set(self.decode_shapes["target"])
        if depths:
            target_shapes |= {g + 1 for g in depths}
        if include_baseline:
            target_shapes.add(1)
        compile_decode(self.target.model, target_shapes, mode=mode)
        compile_decode(self.draft.model, self.decode_shapes["draft"], mode=mode)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        cfg: SamplingConfig,
        generator: torch.Generator | None = None,
        gamma: int | None = None,
        tracker: AcceptanceTracker | None = None,
        domain: str | None = None,
        controller: DepthController | None = None,
    ) -> GenerationResult:
        """Generate up to ``max_new_tokens`` tokens speculatively.

        Args:
            tracker: optional cross-request acceptance statistics. One call is
                one request: a scope is opened for the duration and fed once
                per speculative iteration.
            domain: optional ground-truth label for this request. Recorded on
                the tracker's *evaluation* side only -- it never reaches the
                estimates a controller reads. See :mod:`specdec.stats`.
            controller: optional :class:`~specdec.controller.DepthController`.
                When given it sets ``gamma`` per iteration rather than per
                call, and ``gamma`` is ignored. Correctness is unaffected: the
                accept/reject rule is exact for any ``q`` and any width, and
                each iteration is self-contained, so changing depth between
                iterations changes only speed.
        """
        gamma = gamma if gamma is not None else self.gamma
        # A per-call gamma changes the verification width. If the target was
        # captured for a different width the step silently falls back to eager
        # and the run is several times slower for no visible reason -- so say
        # so instead. With a controller, *every* candidate depth needs
        # capturing, and it is worth failing before the first token rather than
        # partway through a request.
        captured = getattr(self.target.model, "_specdec_decode_shapes", None)
        wanted = sorted(set(controller.depths)) if controller is not None else [gamma]
        if captured is not None:
            missing = [g for g in wanted if g + 1 not in captured]
            if missing:
                need = (
                    f"gamma={missing[0]} needs {missing[0] + 1}"
                    if len(missing) == 1
                    else f"gammas {missing} need widths {[g + 1 for g in missing]}"
                )
                raise ValueError(
                    f"target was compiled for widths {sorted(captured)} but {need}; "
                    "capture them with compile_decode(target.model, shapes) first"
                )
        if controller is not None:
            gamma = controller.depth
        device = prompt_ids.device
        stats = SpecStats()
        # One generate() call is one request. The scope carries the fast
        # in-request estimate Phase 2's controller will read; the tracker
        # behind it keeps the slow cross-request prior that seeds it.
        scope = tracker.new_scope(domain) if tracker is not None else None

        target_cache = self.caches.acquire(self.target.model, "target")
        draft_cache = self.caches.acquire(self.draft.model, "draft")
        cur_ids = prompt_ids.clone()
        prompt_len = int(cur_ids.numel())
        n_target_fwd = n_draft_fwd = 0
        hit_eos = False

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # Prefill both models over the prompt *minus its last token*. Holding
        # that token back is what makes every later step a fixed shape: the
        # target then always enters verification one position behind the
        # sequence, so it feeds exactly (last committed token + gamma
        # proposals), and the draft always enters one position behind too, so
        # it feeds exactly one token. Prefill itself is the only
        # variable-length forward, and it runs once.
        prefill = cur_ids[: prompt_len - 1]
        if prefill.numel():
            forward_with_cache(self.target.model, target_cache, prefill, 0)
            forward_with_cache(self.draft.model, draft_cache, prefill, 0)
            n_target_fwd += 1
            n_draft_fwd += 1

        # Episode accounting for the depth controller. Wall time is taken once
        # per episode rather than once per iteration: a per-iteration timer
        # needs a device sync every step, which is exactly the overhead Phase
        # 0.5 removed. Over a dwell of ~16 iterations the sync is amortised to
        # nothing, and the minimum dwell the anti-thrash rule needs comes free
        # with the same structure.
        ep_tokens = 0
        ep_start = time.perf_counter()

        while int(cur_ids.numel()) - prompt_len < max_new_tokens and not hit_eos:
            seq_len = int(cur_ids.numel())

            # --- 1. Draft phase: propose gamma tokens autoregressively. -------
            draft_tokens: list[torch.Tensor] = []
            q_rows: list[torch.Tensor] = []
            pos = cache_length(draft_cache)
            pending = cur_ids[pos:]
            for _ in range(gamma):
                logits = forward_with_cache(self.draft.model, draft_cache, pending, pos)[-1]
                n_draft_fwd += 1
                pos += int(pending.numel())
                q = logits_to_probs(align_vocab(logits, self.vocab_size), cfg)
                x = sample_from_probs(q, generator)
                draft_tokens.append(x)
                q_rows.append(q)
                pending = x.view(1)

            proposals = torch.stack(draft_tokens)
            q_probs = torch.stack(q_rows)

            # --- 2. Verify phase: one target pass over the proposals. ---------
            # The cache sits at seq_len - 1, so this feeds the last committed
            # token plus all gamma proposals: gamma + 1 tokens, every time.
            t_len = cache_length(target_cache)
            feed = torch.cat([cur_ids[t_len:], proposals])
            logits = forward_with_cache(self.target.model, target_cache, feed, t_len)
            n_target_fwd += 1
            # Row j predicts the token after absolute position t_len + j. We need
            # predictions for absolute positions seq_len-1 .. seq_len+gamma-1,
            # giving the gamma proposal distributions plus the bonus row.
            lo = seq_len - 1 - t_len
            p_probs = logits_to_probs(
                align_vocab(logits[lo : lo + gamma + 1], self.vocab_size), cfg
            )

            # --- 3. Accept / reject. ------------------------------------------
            n_accepted, next_token = verify_and_correct(
                proposals, q_probs, p_probs, cfg, generator
            )
            stats.n_proposed += gamma
            stats.n_accepted += n_accepted
            stats.n_iterations += 1
            stats.accepted_per_iteration.append(n_accepted)
            if scope is not None:
                # arm tracks the depth actually used, which the controller may
                # have changed since the last iteration. Attributing counts to
                # a stale depth would pool measurements taken at different
                # widths, which Arm exists to prevent.
                scope.observe(Arm(self.draft.name, gamma), n_accepted)

            emitted = torch.cat([proposals[:n_accepted], next_token.view(1)])

            # --- 4. Commit, and roll the caches back to what we kept. ----------
            # K/V for rejected proposals were computed for tokens that are not
            # part of the sequence; they must not leak into later attention.
            cur_ids = torch.cat([cur_ids, emitted])
            keep = seq_len + n_accepted
            crop_cache(target_cache, keep)
            crop_cache(draft_cache, keep)

            ep_tokens += int(emitted.numel())

            for offset, tok in enumerate(emitted.tolist()):
                if tok in self.eos_token_ids:
                    cur_ids = cur_ids[: seq_len + offset + 1]
                    hit_eos = True
                    break

            # --- 5. Close the episode, and let the controller pick the depth. --
            if controller is not None:
                controller.note_iteration()
                if controller.episode_done:
                    # The one sync per episode. Without it the elapsed time
                    # would measure how fast Python queued the work, not how
                    # fast the GPU did it, and every depth would look equally
                    # good.
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    now = time.perf_counter()
                    gamma = controller.end_episode(ep_tokens, now - ep_start)
                    ep_tokens, ep_start = 0, time.perf_counter()

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        out = cur_ids[prompt_len : prompt_len + max_new_tokens].tolist()
        return GenerationResult(
            tokens=out,
            n_target_forwards=n_target_fwd,
            n_draft_forwards=n_draft_fwd,
            elapsed_s=elapsed,
            extra={
                "stats": stats,
                "gamma": gamma,
                "draft": self.draft.name,
                "arm": Arm(self.draft.name, gamma),
                "domain": domain,
                "scope": scope,
                "controller": controller,
            },
        )
