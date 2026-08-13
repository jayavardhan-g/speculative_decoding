#!/usr/bin/env python
"""Where does the time actually go?

The project brief flags "draft-switching overhead can silently eat the gains it
is supposed to produce -- measure it, don't assume it's negligible". This is the
measurement. It also answers the prior question: is speculative decoding even
winning on this stack, and if not, which component is responsible?

Everything runs in one process because loading the pool costs ~15 minutes.
"""

from __future__ import annotations

import argparse
import time

import torch

from specdec.baseline import generate_baseline
from specdec.cache_utils import cache_length, forward_with_cache, new_cache
from specdec.models import load_model, load_registry, load_tokenizer
from specdec.sampling import SamplingConfig, align_vocab, logits_to_probs
from specdec.speculative import SpeculativeDecoder, verify_and_correct

PROMPT = "Write a Python function that checks whether a string is a palindrome."


def timeit(fn, n: int = 30, warmup: int = 5) -> float:
    """Median-ish wall time per call in milliseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def bench_forward(model, prompt_ids, n_new: int) -> float:
    """Time one forward of `n_new` tokens against a warm cache."""
    cache = new_cache()
    forward_with_cache(model.model, cache, prompt_ids, 0)
    base_len = cache_length(cache)
    tokens = torch.full((n_new,), 100, dtype=torch.long, device=prompt_ids.device)

    def step():
        # Re-crop each time so every call sees the same cache length.
        if cache_length(cache) > base_len:
            cache.crop(base_len - cache_length(cache))
        forward_with_cache(model.model, cache, tokens, base_len)

    return timeit(step)


def check_drafts_differ(target, drafts, prompt_ids, gamma: int) -> None:
    """Confirm each draft really is a distinct model producing distinct proposals.

    Two drafts reporting identical acceptance statistics is either a genuine
    coincidence on very predictable text or a sign the pool is not being
    swapped at all. Cheap to check, so check.
    """
    print("\n--- draft proposals on the same prefix (greedy) ---")
    cfg = SamplingConfig(temperature=0.0)
    seqs = {}
    for name, draft in drafts.items():
        cache = new_cache()
        ids = prompt_ids.clone()
        proposed = []
        for _ in range(gamma * 4):
            pos = cache_length(cache)
            logits = forward_with_cache(draft.model, cache, ids[pos:], pos)[-1]
            probs = logits_to_probs(align_vocab(logits, draft.vocab_size), cfg)
            tok = probs.argmax()
            proposed.append(int(tok))
            ids = torch.cat([ids, tok.view(1)])
        seqs[name] = proposed
        print(f"  {name:22} {proposed[:16]}")

    names = list(seqs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            same = seqs[names[i]] == seqs[names[j]]
            print(f"  {names[i]} == {names[j]} ? {same}")
    print(f"  id() distinct: {len({id(d.model) for d in drafts.values()}) == len(drafts)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda")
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
    print(f"loaded target + {len(drafts)} drafts\n")

    check_drafts_differ(target, drafts, prompt_ids, args.gamma)

    # ---- component timings -------------------------------------------------
    print("\n--- component timings (ms per call) ---")
    t1 = bench_forward(target, prompt_ids, 1)
    tg = bench_forward(target, prompt_ids, args.gamma + 1)
    print(f"  target forward, 1 token        : {t1:7.2f}")
    print(f"  target forward, {args.gamma + 1} tokens       : {tg:7.2f}")
    for name, draft in drafts.items():
        d1 = bench_forward(draft, prompt_ids, 1)
        print(f"  draft forward, 1 token [{name:18}]: {d1:7.2f}")

    vocab = min(target.vocab_size, min(d.vocab_size for d in drafts.values()))
    logits = torch.randn(args.gamma + 1, target.vocab_size, device=device, dtype=torch.bfloat16)
    ms = timeit(lambda: logits_to_probs(align_vocab(logits, vocab), cfg))
    print(f"  logits_to_probs ({args.gamma + 1}x{vocab})  : {ms:7.2f}")

    p = torch.rand(args.gamma + 1, vocab, device=device)
    p /= p.sum(-1, keepdim=True)
    q = torch.rand(args.gamma, vocab, device=device)
    q /= q.sum(-1, keepdim=True)
    props = torch.randint(0, vocab, (args.gamma,), device=device)
    ms = timeit(lambda: verify_and_correct(props, q, p, cfg))
    print(f"  verify_and_correct (gamma={args.gamma})    : {ms:7.2f}   <- CPU/GPU syncs")

    # ---- what does a single decode step actually cost? ---------------------
    # The end-to-end baseline runs far slower per forward than the microbenchmark
    # above, so the gap is somewhere in the sampling tail, not the forward.
    print("\n--- decode step breakdown (ms per token) ---")
    cache = new_cache()
    logits_live = forward_with_cache(target.model, cache, prompt_ids, 0)[-1]
    base_len = cache_length(cache)
    one = torch.tensor([100], dtype=torch.long, device=device)

    def fwd_only():
        if cache_length(cache) > base_len:
            cache.crop(base_len - cache_length(cache))
        forward_with_cache(target.model, cache, one, base_len)

    def fwd_probs():
        if cache_length(cache) > base_len:
            cache.crop(base_len - cache_length(cache))
        lg = forward_with_cache(target.model, cache, one, base_len)[-1]
        logits_to_probs(align_vocab(lg, vocab), cfg)

    def fwd_probs_sample():
        if cache_length(cache) > base_len:
            cache.crop(base_len - cache_length(cache))
        lg = forward_with_cache(target.model, cache, one, base_len)[-1]
        pr = logits_to_probs(align_vocab(lg, vocab), cfg)
        torch.multinomial(pr, num_samples=1)

    def fwd_full():
        if cache_length(cache) > base_len:
            cache.crop(base_len - cache_length(cache))
        lg = forward_with_cache(target.model, cache, one, base_len)[-1]
        pr = logits_to_probs(align_vocab(lg, vocab), cfg)
        int(torch.multinomial(pr, num_samples=1).squeeze(-1))

    print(f"  forward only                   : {timeit(fwd_only):7.2f}")
    print(f"  + logits_to_probs              : {timeit(fwd_probs):7.2f}")
    print(f"  + multinomial                  : {timeit(fwd_probs_sample):7.2f}")
    print(f"  + int() host sync              : {timeit(fwd_full):7.2f}")

    probs = logits_to_probs(align_vocab(logits_live, vocab), cfg)
    print(f"  multinomial alone ({vocab})   : {timeit(lambda: torch.multinomial(probs, 1)):7.2f}")
    print(f"  argmax alone      ({vocab})   : {timeit(lambda: probs.argmax()):7.2f}")

    # ---- end-to-end, round robin -------------------------------------------
    # Measured repeatedly and interleaved. A single pass through the pool cannot
    # tell a genuinely faster draft apart from one that merely ran later, after
    # GPU clocks and the caching allocator had settled.
    print("\n--- end to end (3 reps, round robin) ---", flush=True)
    decoders = {
        name: SpeculativeDecoder(target, draft, gamma=args.gamma)
        for name, draft in drafts.items()
    }
    for dec in decoders.values():
        dec.generate(prompt_ids, max_new_tokens=8, cfg=cfg)
    generate_baseline(target, prompt_ids, max_new_tokens=8, cfg=cfg)

    baselines: list[float] = []
    per_draft: dict[str, list[float]] = {name: [] for name in decoders}
    reference: list[int] | None = None

    for rep in range(3):
        base = generate_baseline(
            target, prompt_ids, max_new_tokens=args.max_new_tokens, cfg=cfg
        )
        baselines.append(base.tokens_per_second)
        reference = reference or base.tokens
        print(
            f"  rep{rep} baseline               : {base.tokens_per_second:6.1f} tok/s "
            f"({base.elapsed_s * 1000 / base.n_target_forwards:5.1f} ms/forward)",
            flush=True,
        )
        for name, dec in decoders.items():
            r = dec.generate(prompt_ids, max_new_tokens=args.max_new_tokens, cfg=cfg)
            s = r.extra["stats"]
            per_draft[name].append(r.tokens_per_second)
            match = "MATCH" if r.tokens == reference else "*** MISMATCH ***"
            print(
                f"  rep{rep} {name:22} {r.tokens_per_second:6.1f} tok/s "
                f"({r.tokens_per_second / base.tokens_per_second:.2f}x)  "
                f"accept={s.acceptance_rate:.3f}  iters={s.n_iterations}  {match}",
                flush=True,
            )

    print("\n--- summary (best of 3, to discount warmup) ---")
    best_base = max(baselines)
    print(f"  baseline           : {best_base:6.1f} tok/s")
    for name, vals in per_draft.items():
        print(f"  {name:19}: {max(vals):6.1f} tok/s  ({max(vals) / best_base:.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
