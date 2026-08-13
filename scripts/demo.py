#!/usr/bin/env python
"""Run fixed-draft speculative decoding next to the target-only baseline.

A smoke test you can eyeball: same prompt, same sampling config, both paths,
with acceptance statistics and wall-clock timing. Under greedy decoding the two
outputs must be identical -- that identity is the whole correctness claim.

    python scripts/demo.py --prompt "Write a haiku about compilers." --gamma 4
"""

from __future__ import annotations

import argparse
import sys

import torch

from specdec.baseline import generate_baseline
from specdec.cache_utils import CachePool
from specdec.models import load_model, load_registry, load_tokenizer
from specdec.sampling import SamplingConfig
from specdec.speculative import SpeculativeDecoder

DEFAULT_PROMPT = "Write a Python function that checks whether a string is a palindrome."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--draft", default="qwen2.5-1.5b", help="pool member to draft with")
    parser.add_argument("--gamma", type=int, default=4, help="draft depth")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--all-drafts", action="store_true", help="run every draft in the pool"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="capture the decode steps as CUDA graphs (both sides, so the comparison stays fair)",
    )
    parser.add_argument("--max-cache-len", type=int, default=2048)
    args = parser.parse_args()

    cfg = SamplingConfig(temperature=args.temperature, top_p=args.top_p)
    device = torch.device(args.device)
    # A shared pool means the target keeps one cache across every draft, which
    # matters once graphs are captured against its addresses.
    pool = CachePool(max_length=args.max_cache_len if args.compile else None)

    tokenizer = load_tokenizer()
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(text, return_tensors="pt").input_ids[0].to(device)
    eos = {tokenizer.eos_token_id}

    print(f"loading target ...", flush=True)
    target = load_model("target", device=device)

    draft_names = (
        [s.name for s in load_registry().values() if s.role == "draft"]
        if args.all_drafts
        else [args.draft]
    )

    drafts = {name: load_model(name, device=device) for name in draft_names}
    decoders = {
        name: SpeculativeDecoder(
            target, draft, gamma=args.gamma, eos_token_ids=eos, caches=pool
        )
        for name, draft in drafts.items()
    }
    if args.compile:
        print("compiling decode steps (a minute or two) ...", flush=True)
        for decoder in decoders.values():
            decoder.compile()

    # First forwards pay for compilation, graph capture, cuBLAS autotuning and
    # lazy kernel loading. On a short run that is large enough to swamp the
    # measurement entirely -- a cold baseline reports a third of its real
    # throughput, which is enough to invert the conclusion.
    print("warming up ...", flush=True)
    warm = SamplingConfig(temperature=0.0)
    generate_baseline(
        target, prompt_ids, max_new_tokens=8, cfg=warm,
        cache=pool.acquire(target.model, "target"),
    )
    for decoder in decoders.values():
        decoder.generate(prompt_ids, max_new_tokens=8, cfg=warm)

    print("running target-only baseline ...", flush=True)
    baseline = generate_baseline(
        target,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        cfg=cfg,
        eos_token_ids=eos,
        generator=torch.Generator(device=device).manual_seed(args.seed),
        cache=pool.acquire(target.model, "target"),
    )
    print(f"\n=== target-only ===")
    print(f"{baseline.n_generated} tokens in {baseline.elapsed_s:.2f}s "
          f"= {baseline.tokens_per_second:.1f} tok/s")
    print(tokenizer.decode(baseline.tokens))

    for name, decoder in decoders.items():
        result = decoder.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            cfg=cfg,
            generator=torch.Generator(device=device).manual_seed(args.seed),
        )
        stats = result.extra["stats"]

        print(f"\n=== speculative: {name}, gamma={args.gamma} ===")
        print(f"{result.n_generated} tokens in {result.elapsed_s:.2f}s "
              f"= {result.tokens_per_second:.1f} tok/s "
              f"({result.tokens_per_second / baseline.tokens_per_second:.2f}x)")
        print(f"acceptance rate      : {stats.acceptance_rate:.3f} "
              f"({stats.n_accepted}/{stats.n_proposed})")
        print(f"tokens / target pass : {stats.mean_accepted_per_iteration:.2f}")
        print(f"target forwards      : {result.n_target_forwards} "
              f"(baseline used {baseline.n_target_forwards})")
        print(tokenizer.decode(result.tokens))

        if cfg.is_greedy:
            verdict = "MATCH" if result.tokens == baseline.tokens else "*** MISMATCH ***"
            print(f"\ngreedy equality vs target-only: {verdict}")
            if result.tokens != baseline.tokens:
                return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
