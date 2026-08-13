"""Correctness on the real Qwen2.5 pool.

The tiny-model tests carry the statistical weight; these confirm the same
guarantees hold with real checkpoints, real vocabulary widths (152064 target vs
151936 draft) and bf16 arithmetic -- where numerical noise in the ``p(x)/q(x)``
ratio is a genuine concern that toy float32 models do not surface.

Run with:  pytest -m gpu
"""

from __future__ import annotations

import os

import pytest
import torch

from specdec.baseline import generate_baseline
from specdec.models import load_model, load_registry, load_tokenizer
from specdec.sampling import SamplingConfig
from specdec.speculative import SpeculativeDecoder

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

PROMPTS = {
    "code": "Write a Python function that returns the n-th Fibonacci number.",
    "chat": "What are three good reasons to learn to cook at home?",
    "summarisation": (
        "Summarise in two sentences: The city council voted on Tuesday to expand "
        "the bike lane network by forty kilometres over the next three years, "
        "citing rising cyclist injury rates and pressure from commuter groups."
    ),
}


def _device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")
    return torch.device("cuda")


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


@pytest.fixture(scope="module")
def target(_pool_device):
    return load_model("target", device=_pool_device)


@pytest.fixture(scope="module")
def _pool_device():
    return _device()


@pytest.fixture(scope="module")
def drafts(_pool_device):
    specs = [s for s in load_registry().values() if s.role == "draft"]
    return {s.name: load_model(s.name, device=_pool_device) for s in specs}


def _encode(tokenizer, prompt: str, device) -> torch.Tensor:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    return tokenizer(text, return_tensors="pt").input_ids[0].to(device)


@pytest.mark.parametrize("domain", sorted(PROMPTS))
@pytest.mark.parametrize("gamma", [1, 4, 8])
def test_greedy_matches_target_only(target, drafts, tokenizer, _pool_device, domain, gamma):
    """Token-for-token equality with target-only greedy decoding."""
    cfg = SamplingConfig(temperature=0.0)
    prompt_ids = _encode(tokenizer, PROMPTS[domain], _pool_device)
    eos = {tokenizer.eos_token_id}

    reference = generate_baseline(
        target, prompt_ids, max_new_tokens=64, cfg=cfg, eos_token_ids=eos
    )

    for name, draft in drafts.items():
        decoder = SpeculativeDecoder(target, draft, gamma=gamma, eos_token_ids=eos)
        result = decoder.generate(prompt_ids, max_new_tokens=64, cfg=cfg)
        assert result.tokens == reference.tokens, (
            f"{name} @ gamma={gamma} on {domain!r} diverged from target-only greedy:\n"
            f"  speculative: {tokenizer.decode(result.tokens)!r}\n"
            f"  target-only: {tokenizer.decode(reference.tokens)!r}"
        )


@pytest.mark.parametrize("domain", sorted(PROMPTS))
def test_acceptance_rate_is_plausible(target, drafts, tokenizer, _pool_device, domain):
    """Sanity floor: a same-family draft should not be near-zero acceptance.

    This is a smoke test, not a performance claim -- Phase 3 does the real
    measurement. It exists to catch a silently misaligned verification pass,
    which shows up as an acceptance rate barely above chance.
    """
    cfg = SamplingConfig(temperature=0.0)
    prompt_ids = _encode(tokenizer, PROMPTS[domain], _pool_device)

    for name, draft in drafts.items():
        decoder = SpeculativeDecoder(target, draft, gamma=4)
        result = decoder.generate(prompt_ids, max_new_tokens=64, cfg=cfg)
        rate = result.extra["stats"].acceptance_rate
        assert rate > 0.25, (
            f"{name} on {domain!r}: acceptance rate {rate:.3f} is implausibly low for a "
            "same-family draft -- suspect misaligned verification indexing"
        )


def test_vocab_widths_differ_as_expected(target, drafts):
    """Guards the align_vocab path against silently becoming a no-op."""
    assert any(d.vocab_size != target.vocab_size for d in drafts.values()), (
        "expected at least one draft with a narrower embedding than the target"
    )
