#!/usr/bin/env python
"""Do the drafts actually separate by domain?

This is the question Phase 2 rests on. The whole premise of switching drafts at
runtime is that no single draft is best everywhere -- if all three behave the
same way on code, chat and summarisation, a controller has nothing to exploit
and can only add overhead. That premise is currently *assumed*, and one
observation already points the other way: on the single code prompt
``profile_overhead.py`` uses, the code-specialised Coder-1.5B draft has **lower**
acceptance (0.825) than its general-purpose twin (0.911), despite being
architecturally identical and costing the same per forward.

There is a plausible reason. Acceptance measures how close ``q`` is to ``p``,
where ``p`` is the *target's* distribution -- and the target is a general
instruct model. A domain-specialised draft is further from a general target even
on its own domain, so specialisation can cost acceptance rather than buy it.
What earns acceptance may be distributional proximity to the target, not task
competence. If that holds, "swap in the domain expert" is the wrong axis and
Phase 2 should be designed around depth and size instead.

One prompt cannot settle that, so this sweeps several prompts per domain across
every draft and reports acceptance and throughput per domain.

This is **not** Phase 3. Phase 3 benchmarks HumanEval / ShareGPT / CNN-DailyMail
properly. This is the cheap precursor that decides whether Phase 2's design
needs to change before it is written.

Measurement discipline, all of it learned the hard way (see PROGRESS.md §4d):

* both sides compiled -- an eager baseline would report the compiler's win
* a discarded warm-up rep -- the first pass reported 0.49x and 7.64x for drafts
  that both settle near 2.0x
* round robin over the drafts within each rep, never one draft at a time
* the baseline projected onto the canonical vocabulary the decoders use

Everything runs in one process because loading the pool costs 20-40 minutes.
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from specdec.baseline import generate_baseline
from specdec.cache_utils import CachePool
from specdec.compile_utils import compile_decode, warmup_decode
from specdec.models import load_model, load_registry, load_tokenizer
from specdec.sampling import SamplingConfig
from specdec.speculative import SpeculativeDecoder
from specdec.stats import AcceptanceTracker, Arm

# Several prompts per domain: a single prompt conflates "this domain" with
# "this prompt", and the observation that motivates this script came from a
# sample of one.
PROMPTS: dict[str, list[str]] = {
    "code": [
        "Write a Python function that checks whether a string is a palindrome.",
        "Implement binary search over a sorted list of integers in Python, "
        "returning the index of the target or -1 if it is absent.",
        "Write a Python class implementing a least-recently-used cache with "
        "get and put, both O(1).",
    ],
    "chat": [
        "What are three good reasons to learn to cook at home?",
        "I'm nervous about giving a best man speech next month. Any advice?",
        "Explain the difference between weather and climate to someone with no "
        "science background.",
    ],
    "summarisation": [
        "Summarise in two sentences: The city council voted on Tuesday to expand "
        "the bike lane network by forty kilometres over the next three years, "
        "citing rising cyclist injury rates and pressure from commuter groups.",
        "Summarise in two sentences: Researchers reported that a decade-long study "
        "of coastal erosion found the shoreline retreating roughly one metre a "
        "year, faster at beaches where dune vegetation had been cleared for "
        "development, and slower where restoration had been funded.",
        "Summarise in two sentences: The quarterly filing showed revenue up eleven "
        "percent year on year while operating costs rose nineteen percent, driven "
        "mainly by warehouse expansion and a one-off legal settlement the company "
        "described as not indicative of ongoing operations.",
    ],
}


def roles(target, drafts):
    yield target, "target"
    for lm in drafts.values():
        yield lm, "draft"


def encode(tokenizer, text: str, device) -> torch.Tensor:
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    return tokenizer(chat, return_tensors="pt").input_ids[0].to(device)


def sweep(target, drafts, pool, prompts, cfg, gamma, max_new, reps, tracker):
    """Round robin over drafts, within prompt, within domain, within rep.

    Returns ``{(domain, draft): [speedup, ...]}``. Acceptance is not returned:
    it goes into the tracker, keyed by domain, which is the whole point of
    Phase 1's evaluation view and the thing Phase 3 will read.
    """
    decoders = {
        name: SpeculativeDecoder(target, draft, gamma=gamma, caches=pool)
        for name, draft in drafts.items()
    }
    canonical = min(d.vocab_size for d in decoders.values())
    speedups: dict[tuple[str, str], list[float]] = {}

    for rep in range(-1, reps):
        warming = rep < 0
        for domain, prompt_list in prompts.items():
            for i, prompt_ids in enumerate(prompt_list):
                base = generate_baseline(
                    target,
                    prompt_ids,
                    max_new_tokens=max_new,
                    cfg=cfg,
                    vocab_size=canonical,
                    cache=pool.acquire(target.model, "target"),
                )
                for name, dec in decoders.items():
                    # The tracker only sees real reps. A warm-up generation is
                    # numerically identical but its statistics are as valid as
                    # any other -- it is the *timing* that is junk. Excluding it
                    # anyway keeps the acceptance table and the speedup table
                    # describing exactly the same set of generations.
                    r = dec.generate(
                        prompt_ids,
                        max_new_tokens=max_new,
                        cfg=cfg,
                        tracker=None if warming else tracker,
                        domain=domain,
                    )
                    if warming:
                        continue
                    speedups.setdefault((domain, name), []).append(
                        r.tokens_per_second / base.tokens_per_second
                    )
                    print(
                        f"  rep{rep} {domain:14} p{i} {name:24} "
                        f"{r.tokens_per_second:7.1f} tok/s "
                        f"({r.tokens_per_second / base.tokens_per_second:.2f}x)  "
                        f"accept={r.extra['stats'].acceptance_rate:.3f}",
                        flush=True,
                    )
    return speedups


def report(tracker, speedups, drafts, gamma) -> None:
    print(f"\n=== per-domain acceptance and throughput, gamma={gamma} ===", flush=True)
    header = f"  {'domain':<15} {'draft':<24} {'accept':>7} {'tok/iter':>9} {'speedup':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    best_by_accept: dict[str, tuple[str, float]] = {}
    best_by_speed: dict[str, tuple[str, float]] = {}
    for domain in tracker.evaluation.domains:
        for name in drafts:
            stats = tracker.evaluation.stats(domain, Arm(name, gamma))
            if not stats.n_iterations:
                continue
            runs = speedups.get((domain, name), [])
            speed = statistics.median(runs) if runs else float("nan")
            shown = f"{speed:7.2f}x" if speed == speed else f"{'--':>8}"
            print(
                f"  {domain:<15} {name:<24} {stats.acceptance_rate:7.3f} "
                f"{stats.tokens_per_iteration:9.2f} {shown}"
            )
            if stats.acceptance_rate > best_by_accept.get(domain, ("", -1.0))[1]:
                best_by_accept[domain] = (name, stats.acceptance_rate)
            if speed == speed and speed > best_by_speed.get(domain, ("", -1.0))[1]:
                best_by_speed[domain] = (name, speed)
        print()

    print("=== does the winner change by domain? ===")
    for label, best in (("by acceptance", best_by_accept), ("by throughput", best_by_speed)):
        winners = {d: n for d, (n, _) in best.items()}
        distinct = set(winners.values())
        print(f"  {label:14} " + ", ".join(f"{d}={n}" for d, n in winners.items()))
        # "no measurements" and "no separation" are different states, and
        # collapsing them would report an absence of data as a finding.
        if not winners:
            verdict = "NO DATA -- nothing was measured on this axis, so no conclusion"
        elif len(distinct) > 1:
            verdict = (
                f"SEPARATES -- {len(distinct)} different winners across "
                f"{len(winners)} domains; a controller has something to exploit"
            )
        else:
            verdict = (
                f"NO SEPARATION -- {distinct.pop()} wins on all {len(winners)} domains; "
                "adaptive draft *choice* buys nothing here, and Phase 2 should be "
                "rethought around draft depth rather than draft identity"
            )
        print(f"  {'':14} -> {verdict}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gammas", type=int, nargs="*", default=[4])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--max-cache-len", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    cfg = SamplingConfig(temperature=0.0)
    tokenizer = load_tokenizer()
    prompts = {
        domain: [encode(tokenizer, t, device) for t in texts]
        for domain, texts in PROMPTS.items()
    }

    print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
    target = load_model("target", device=device)
    drafts = {
        s.name: load_model(s.name, device=device)
        for s in load_registry().values()
        if s.role == "draft"
    }
    n_gen = sum(len(v) for v in prompts.values()) * (len(drafts) + 1) * (args.reps + 1)
    print(
        f"target {target.name} ({target.n_layers} layers) + {len(drafts)} drafts; "
        f"{n_gen} generations per gamma\n",
        flush=True,
    )

    pool = CachePool(max_length=args.max_cache_len)
    print("compiling decode steps ...", flush=True)
    t0 = time.perf_counter()
    shapes = {1, 2} | {g + 1 for g in args.gammas}
    for lm, role in roles(target, drafts):
        compile_decode(lm.model, shapes)
        warmup_decode(lm.model, lambda m=lm, r=role: pool.acquire(m.model, r), shapes, device)
    print(f"compiled in {time.perf_counter() - t0:.0f}s", flush=True)

    for gamma in args.gammas:
        # A fresh tracker per gamma. Arm already keys on depth so one tracker
        # would stay correct, but a separate table per depth is what a human
        # reading this output actually wants to compare.
        tracker = AcceptanceTracker()
        print(f"\n--- sweeping gamma={gamma} ---", flush=True)
        speedups = sweep(
            target, drafts, pool, prompts, cfg, gamma,
            args.max_new_tokens, args.reps, tracker,
        )
        report(tracker, speedups, drafts, gamma)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
