"""Shared fixtures.

The heavy correctness tests run against *tiny randomly-initialised* Qwen2
models rather than the real pool. That is on purpose: statistical tests of
distribution equality need tens of thousands of samples to have any power, and
a 7B model gives you a few dozen. A 2-layer toy model exercises exactly the
same engine code -- cache indexing, rollback, vocab alignment, accept/reject --
at a sample count where a broken verification rule actually fails the test.

The real pool is exercised separately by the ``gpu``-marked tests.
"""

from __future__ import annotations

import pytest
import torch

from specdec.cache_utils import forward_with_cache
from specdec.models import LoadedModel, ModelSpec
from specdec.sampling import align_vocab

TINY_VOCAB_TARGET = 8
TINY_VOCAB_DRAFT = 6  # deliberately narrower, to exercise align_vocab padding


def _tiny_model(vocab_size: int, hidden: int, layers: int, seed: int) -> LoadedModel:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(config)
    model.eval()
    # Random init gives near-uniform logits, which makes the draft look like a
    # perfect predictor and hides bugs. Scale the head up so p and q are
    # genuinely different, peaked distributions -- that is the regime where an
    # incorrect accept/reject rule actually shifts the output.
    with torch.no_grad():
        model.lm_head.weight.mul_(6.0)
    spec = ModelSpec(name=f"tiny-{hidden}", hf_id="<random>", role="draft")
    return LoadedModel(spec=spec, model=model, vocab_size=vocab_size)


@pytest.fixture(scope="session")
def tiny_target() -> LoadedModel:
    return _tiny_model(TINY_VOCAB_TARGET, hidden=32, layers=2, seed=0)


@pytest.fixture(scope="session")
def tiny_draft() -> LoadedModel:
    return _tiny_model(TINY_VOCAB_DRAFT, hidden=16, layers=1, seed=1)


@pytest.fixture(scope="session")
def tiny_prompt() -> torch.Tensor:
    return torch.tensor([1, 2, 3, 0, 4], dtype=torch.long)


# --------------------------------------------------------------------------
# The real pool, for the gpu-marked tests.
#
# Session-scoped because loading it costs minutes: the eager guarantees and
# their compiled counterparts live in different files but must share one load.
# The compiled tests therefore have to hand the models back uncompiled, since
# compilation mutates them in place -- see compile_utils.uncompile.
# --------------------------------------------------------------------------

REAL_PROMPTS = {
    "code": "Write a Python function that returns the n-th Fibonacci number.",
    "chat": "What are three good reasons to learn to cook at home?",
    "summarisation": (
        "Summarise in two sentences: The city council voted on Tuesday to expand "
        "the bike lane network by forty kilometres over the next three years, "
        "citing rising cyclist injury rates and pressure from commuter groups."
    ),
}


def divergence_report(tokens, reference, tokenizer=None) -> str:
    """Describe where greedy output stopped matching, for assertion messages.

    Under greedy decoding one flipped argmax redirects everything after it, so
    a bare "not equal" hides the only thing worth knowing: diverging at token 2
    is a broken engine, while diverging at token 60 after a long identical
    prefix is bf16 noise crossing a near-tie. Different problems, different
    fixes.
    """
    if tokens == reference:
        return "identical"
    n = min(len(tokens), len(reference))
    i = next((k for k in range(n) if tokens[k] != reference[k]), n)
    out = [f"diverges at token {i} of {len(reference)}: {tokens[i:i + 1]} vs {reference[i:i + 1]}"]
    if tokenizer is not None:
        out.append(f"  common prefix: {tokenizer.decode(reference[:i])!r}")
        out.append(f"  then got     : {tokenizer.decode(tokens[i:i + 12])!r}")
        out.append(f"  expected     : {tokenizer.decode(reference[i:i + 12])!r}")
    return "\n".join(out)


def assert_matches_or_diverges_at_a_tie(
    target, prompt_ids, tokens, reference, vocab_size, pool, tokenizer, context: str
) -> float | None:
    """Equal outputs, or a first difference the model itself could not resolve.

    Strict token equality is the right bar for the eager engine, which is
    bit-reproducible across batch widths. It is the wrong bar once the step is
    compiled: inductor emits a shape-specialised kernel per input width, the
    engine drafts through one width and verifies through another, and bf16
    logits routinely contain *exact ties* between two ids. A one-ulp difference
    at a tied position flips the token and redirects the rest of the sequence.

    So instead of asserting the sequences match, this asserts something sharper
    where they don't: replay the target over the agreed prefix, and require the
    position where they parted to have been a near-tie. A divergence at a
    position with a decisive margin is a real bug -- misindexed verification,
    stale cache -- and still fails.

    Returns the top-1/top-2 margin at the divergence, or None if identical.
    """
    if tokens == reference:
        return None

    n = min(len(tokens), len(reference))
    i = next((k for k in range(n) if tokens[k] != reference[k]), n)

    cache = pool.acquire(target.model, "tie-check")
    prefix = torch.cat([prompt_ids, torch.tensor(reference[:i], dtype=torch.long, device=prompt_ids.device)])
    logits = align_vocab(forward_with_cache(target.model, cache, prefix, 0)[-1].float(), vocab_size)
    top2 = logits.topk(2).values
    margin = float(top2[0] - top2[1])

    # bf16 near 20 has an ulp of 1/16, so anything at or below one ulp is a
    # position where "the argmax" is not well defined to begin with.
    assert margin <= 0.0625, (
        f"{context}: diverged at token {i} of {len(reference)} "
        f"({tokens[i:i + 1]} vs {reference[i:i + 1]}) where the target's top-1/top-2 margin "
        f"was {margin:.5f} -- decisive, not a tie. That is a real disagreement about the "
        f"distribution, not bf16 noise.\n"
        + divergence_report(tokens, reference, tokenizer)
    )
    return margin


@pytest.fixture(scope="session")
def real_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")
    return torch.device("cuda")


@pytest.fixture(scope="session")
def tokenizer():
    from specdec.models import load_tokenizer

    return load_tokenizer()


@pytest.fixture(scope="session")
def real_target(real_device):
    from specdec.models import load_model

    return load_model("target", device=real_device)


@pytest.fixture(scope="session")
def real_drafts(real_device):
    from specdec.models import load_model, load_registry

    return {
        s.name: load_model(s.name, device=real_device)
        for s in load_registry().values()
        if s.role == "draft"
    }


@pytest.fixture(scope="session")
def real_prompts(tokenizer, real_device) -> dict[str, torch.Tensor]:
    out = {}
    for domain, prompt in REAL_PROMPTS.items():
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        out[domain] = tokenizer(text, return_tensors="pt").input_ids[0].to(real_device)
    return out
