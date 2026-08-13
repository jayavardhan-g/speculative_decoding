#!/usr/bin/env python
"""Where does the time actually go, and what does compiling the step change?

The project brief flags "draft-switching overhead can silently eat the gains it
is supposed to produce -- measure it, don't assume it's negligible". This is the
measurement, and the first run of it found something worse than eaten gains:
speculative decoding was *slower* than the baseline, because at batch size 1 an
eager forward costs ``n_layers x (launch overhead)`` and barely notices model
size, so a small draft was no cheaper than the large target.

So the script now reports both regimes side by side:

* per-model forward cost, eager and compiled, divided by layer count -- the
  eager column should be flat across models and the compiled column should not
* a cost-model prediction of the speedup, to check the end-to-end number is
  understood rather than merely observed
* end-to-end throughput, round robin over the pool, with greedy output compared
  against the baseline token for token

Everything runs in one process because loading the pool costs minutes.
"""

from __future__ import annotations

import argparse
import time

import torch

from specdec.baseline import generate_baseline
from specdec.cache_utils import CachePool, cache_length, crop_cache, forward_with_cache
from specdec.compile_utils import compile_decode, warmup_decode
from specdec.models import load_model, load_registry, load_tokenizer
from specdec.sampling import SamplingConfig, align_vocab, logits_to_probs
from specdec.speculative import SpeculativeDecoder, verify_and_correct

PROMPT = "Write a Python function that checks whether a string is a palindrome."


def timeit(fn, n: int = 30, warmup: int = 5) -> float:
    """Mean wall time per call in milliseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def bench_forward(model, pool, role: str, prompt_ids, n_new: int) -> float:
    """Time one forward of ``n_new`` tokens against a warm cache.

    ``role`` must be the one the end-to-end run uses for this model, so that
    both go through the same cache. A second cache would mean a second set of
    K/V addresses, and a captured graph belongs to the addresses it recorded
    against -- alternating between two would force a re-record on every call
    and quietly measure recording rather than execution.
    """
    cache = pool.acquire(model, role)
    forward_with_cache(model, cache, prompt_ids, 0)
    base_len = cache_length(cache)
    tokens = torch.full((n_new,), 100, dtype=torch.long, device=prompt_ids.device)

    def step():
        crop_cache(cache, base_len)  # so every call sees the same cache length
        forward_with_cache(model, cache, tokens, base_len)

    return timeit(step)


def describe_divergence(tokens: list[int], reference: list[int]) -> str:
    """Where greedy output stopped agreeing with the baseline, if it did.

    Under greedy decoding a single flipped argmax sends the whole remaining
    sequence somewhere else, so a bare MISMATCH says nothing about severity.
    Diverging at token 2 is a broken engine; diverging at token 60 after a long
    identical prefix is bf16 noise crossing a near-tie, which is a different
    problem with a different fix.
    """
    if tokens == reference:
        return "MATCH"
    n = min(len(tokens), len(reference))
    i = next((k for k in range(n) if tokens[k] != reference[k]), n)
    return f"*** DIVERGES AT {i}/{len(reference)} ({tokens[i:i+1]} vs {reference[i:i+1]}) ***"


def roles(target, drafts) -> list[tuple[object, str]]:
    """Every model with the cache role it uses throughout this script."""
    return [(target, "target")] + [(d, "draft") for d in drafts.values()]


def forward_table(title: str, target, drafts, pool, prompt_ids, verify_width: int) -> dict:
    """Per-model forward cost, normalised by depth."""
    print(f"\n--- forward cost, {title} (batch 1) ---")
    print(f"  {'model':24} {'layers':>6} {'1 tok':>9} {'ms/layer':>9} {f'{verify_width} tok':>9}")
    costs = {}
    for lm, role in roles(target, drafts):
        one = bench_forward(lm.model, pool, role, prompt_ids, 1)
        wide = bench_forward(lm.model, pool, role, prompt_ids, verify_width)
        costs[lm.name] = (one, wide)
        print(f"  {lm.name:24} {lm.n_layers:6} {one:9.2f} {one / lm.n_layers:9.3f} {wide:9.2f}")
    return costs


def iteration_breakdown(target, draft, pool, prompt_ids, cfg, gamma, costs) -> None:
    """Everything one speculative iteration does, itemised.

    Before compilation the forwards were ~18ms each and nothing else was worth
    measuring. Afterwards a forward can be under 2ms, and per-iteration Python
    work that used to round to zero -- building probability rows over a 152k
    vocabulary, host syncs inside the accept/reject loop, one counter write per
    layer to roll the caches back -- is suddenly a real share of the budget.
    """
    device = prompt_ids.device
    vocab = min(target.vocab_size, draft.vocab_size)
    print(f"\n--- one iteration, itemised (gamma={gamma}) ---")

    forwards = gamma * costs[draft.name][0] + costs[target.name][1]
    print(f"  {gamma} draft forwards + 1 verify      : {forwards:7.3f} ms")

    logits = torch.randn(gamma + 1, target.vocab_size, device=device, dtype=torch.bfloat16)
    ms = timeit(lambda: logits_to_probs(align_vocab(logits, vocab), cfg))
    print(f"  logits_to_probs ({gamma + 1}x{vocab})    : {ms:7.3f} ms")

    p = torch.rand(gamma + 1, vocab, device=device)
    p /= p.sum(-1, keepdim=True)
    q = torch.rand(gamma, vocab, device=device)
    q /= q.sum(-1, keepdim=True)
    props = torch.randint(0, vocab, (gamma,), device=device)
    ms = timeit(lambda: verify_and_correct(props, q, p, cfg))
    print(f"  verify_and_correct                : {ms:7.3f} ms   <- host syncs")

    # Rollback writes one counter per layer, so its cost scales with depth.
    for lm, role in ((target, "target"), (draft, "draft")):
        cache = pool.acquire(lm.model, role)
        forward_with_cache(lm.model, cache, prompt_ids, 0)
        base = cache_length(cache)
        forward_with_cache(lm.model, cache, prompt_ids[:2], base)

        def rollback(cache=cache, base=base):
            cache.length = base + 2  # pretend we advanced, then undo it
            crop_cache(cache, base)

        ms = timeit(rollback)
        print(f"  crop_cache, {lm.name:20} : {ms:7.3f} ms   ({lm.n_layers} layers)")


def predict_speedup(costs, target_name, draft_name, gamma, accept_rate) -> float:
    """What the component timings say the end-to-end speedup should be.

    Expected tokens per iteration for acceptance rate ``a`` is the usual
    ``(1 - a^(gamma+1)) / (1 - a)``: each proposal is accepted independently
    with probability ``a``, and one bonus or correction token always follows.
    """
    draft_one = costs[draft_name][0]
    target_one, target_wide = costs[target_name]
    a = min(accept_rate, 0.999999)
    tokens = (1 - a ** (gamma + 1)) / (1 - a)
    spec_ms_per_token = (gamma * draft_one + target_wide) / tokens
    return target_one / spec_ms_per_token


def end_to_end(title, target, drafts, pool, prompt_ids, cfg, gamma, max_new, reps) -> dict:
    """Round robin: baseline and every draft, interleaved and repeated.

    A single pass through the pool cannot tell a genuinely faster draft apart
    from one that merely ran later, after clocks and the caching allocator had
    settled -- an early version of this script reported a 2.15x that was
    entirely warmup.
    """
    print(f"\n--- end to end, {title} ({reps} reps, round robin, gamma={gamma}) ---", flush=True)
    decoders = {
        name: SpeculativeDecoder(target, draft, gamma=gamma, caches=pool)
        for name, draft in drafts.items()
    }
    # The baseline must be projected onto the same canonical vocabulary the
    # decoders use, or the greedy comparison below is between distributions
    # over different id spaces and proves nothing either way.
    canonical = min(d.vocab_size for d in decoders.values())
    baselines: list[float] = []
    per_draft: dict[str, list[float]] = {name: [] for name in decoders}
    accept: dict[str, list[float]] = {name: [] for name in decoders}
    reference: list[int] | None = None

    # Rep 0 is a throwaway. warmup_decode captures the graphs, but the first
    # pass through the *end-to-end* path at the real prompt length still pays
    # one-off costs, and it pays them unevenly across the pool: an earlier run
    # of this script reported 0.49x and 7.44x for two drafts in the same rep,
    # then 2.03x and 1.91x for the same two drafts in every rep after.
    for rep in range(-1, reps):
        warming = rep < 0
        label = "warmup" if warming else f"rep{rep}"
        base = generate_baseline(
            target,
            prompt_ids,
            max_new_tokens=max_new,
            cfg=cfg,
            vocab_size=canonical,
            cache=pool.acquire(target.model, "target"),
        )
        if not warming:
            baselines.append(base.tokens_per_second)
        reference = reference if reference is not None else base.tokens
        # The baseline is compared against its own first run. It has no
        # speculation in it at all, so anything but MATCH here means the target
        # is not reproducible run to run, and every other comparison below is
        # measuring that rather than the engine.
        drift = "" if base.tokens == reference else f"  <- NOT REPEATABLE: {describe_divergence(base.tokens, reference)}"
        print(
            f"  {label:6} {'baseline':24} {base.tokens_per_second:7.1f} tok/s "
            f"({base.elapsed_s * 1000 / base.n_target_forwards:6.2f} ms/forward){drift}",
            flush=True,
        )
        for name, dec in decoders.items():
            r = dec.generate(prompt_ids, max_new_tokens=max_new, cfg=cfg)
            s = r.extra["stats"]
            if not warming:
                per_draft[name].append(r.tokens_per_second)
                accept[name].append(s.acceptance_rate)
            print(
                f"  {label:6} {name:24} {r.tokens_per_second:7.1f} tok/s "
                f"({r.tokens_per_second / base.tokens_per_second:.2f}x)  "
                f"accept={s.acceptance_rate:.3f}  iters={s.n_iterations}  "
                f"{describe_divergence(r.tokens, reference)}",
                flush=True,
            )
    return {"baseline": max(baselines)} | {
        n: (max(v), sum(accept[n]) / len(accept[n])) for n, v in per_draft.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=int, default=4, help="draft depth for the main run")
    parser.add_argument(
        "--sweep-gammas",
        type=int,
        nargs="*",
        default=[],
        help="extra draft depths to run compiled, after the main comparison",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--max-cache-len", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--skip-eager",
        action="store_true",
        help="skip the uncompiled measurements, which are slow and already reported",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    cfg = SamplingConfig(temperature=0.0)
    tokenizer = load_tokenizer()
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(text, return_tensors="pt").input_ids[0].to(device)

    print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
    target = load_model("target", device=device)
    drafts = {
        s.name: load_model(s.name, device=device)
        for s in load_registry().values()
        if s.role == "draft"
    }
    print(f"target {target.name} ({target.n_layers} layers) + {len(drafts)} drafts\n", flush=True)

    pool = CachePool(max_length=args.max_cache_len)
    verify_width = args.gamma + 1
    eager_costs = eager_e2e = None
    if not args.skip_eager:
        eager_costs = forward_table("eager", target, drafts, pool, prompt_ids, verify_width)
        eager_e2e = end_to_end(
            "eager", target, drafts, pool, prompt_ids, cfg,
            args.gamma, args.max_new_tokens, args.reps,
        )

    # --- compile every decode shape the run will use -------------------------
    # Both sides get the same treatment: a compiled speculative run measured
    # against an eager baseline would report a speedup that is the compiler's.
    # Every model gets all three widths: 1 for baseline and draft steps, 2 for
    # the draft step after a fully-accepted iteration, verify_width for
    # verification. Capturing a width a model never uses only costs compile
    # time; missing one it does use makes that step silently run eager.
    print("\ncompiling decode steps ...", flush=True)
    t0 = time.perf_counter()
    shapes = {1, 2, verify_width} | {g + 1 for g in args.sweep_gammas}
    for lm, role in roles(target, drafts):
        compile_decode(lm.model, shapes)
        warmup_decode(lm.model, lambda m=lm, r=role: pool.acquire(m.model, r), shapes, device)
    print(f"compiled in {time.perf_counter() - t0:.0f}s", flush=True)

    comp_costs = forward_table("compiled", target, drafts, pool, prompt_ids, verify_width)
    if eager_costs:
        print("\n  speedup from compiling, 1-token forward:")
        for name in comp_costs:
            print(f"    {name:24} {eager_costs[name][0] / comp_costs[name][0]:5.1f}x")

    iteration_breakdown(
        target, next(iter(drafts.values())), pool, prompt_ids, cfg, args.gamma, comp_costs
    )

    comp_e2e = end_to_end(
        "compiled", target, drafts, pool, prompt_ids, cfg,
        args.gamma, args.max_new_tokens, args.reps,
    )

    # --- does the cost model explain the end-to-end number? ------------------
    print("\n--- predicted vs measured speedup (compiled) ---")
    print(f"  {'draft':24} {'accept':>7} {'predicted':>10} {'measured':>9}")
    for name in drafts:
        measured_tps, accept_rate = comp_e2e[name]
        pred = predict_speedup(comp_costs, target.name, name, args.gamma, accept_rate)
        print(
            f"  {name:24} {accept_rate:7.3f} {pred:9.2f}x {measured_tps / comp_e2e['baseline']:8.2f}x"
        )

    # --- how does draft depth trade off against acceptance? ------------------
    # Deeper drafting amortises the verify over more tokens but compounds the
    # chance of an early rejection throwing the rest away, so there is an
    # optimum and it moves with acceptance rate -- which is exactly the knob
    # Phase 2's controller has to set per domain.
    for g in sorted(set(args.sweep_gammas) - {args.gamma}):
        end_to_end(
            f"compiled, gamma={g}", target, drafts, pool, prompt_ids, cfg,
            g, args.max_new_tokens, args.reps,
        )

    print("\n--- summary (best of reps) ---")
    for title, res in (("eager", eager_e2e), ("compiled", comp_e2e)):
        if res is None:
            continue
        print(f"  {title:9} baseline           : {res['baseline']:7.1f} tok/s")
        for name in drafts:
            tps = res[name][0]
            print(f"  {title:9} {name:19}: {tps:7.1f} tok/s  ({tps / res['baseline']:.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
