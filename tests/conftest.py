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


def shape_agreement(stats, gamma: int) -> tuple[int, int]:
    """Argmax agreements over the positions actually verified, not proposed.

    ``SpecStats.acceptance_rate`` divides by ``n_proposed``, which counts every
    drafted token including those discarded after a rejection. Those were never
    compared against the target -- verification stops at the first disagreement
    -- so scoring them as disagreements understates agreement, and understates
    it more the larger ``gamma`` is.

    That distinction does not matter for the usual reading of acceptance rate,
    where wasted draft work is exactly what you want to count. It matters here,
    where the claim is specifically about how often two kernel widths pick the
    same argmax: one bf16 near-tie flip at index 1 of a gamma=4 iteration turns
    into three apparent disagreements, which is enough to sink a floor.

    An iteration that accepted all ``gamma`` proposals verified ``gamma``
    positions. One that accepted ``n < gamma`` verified ``n + 1``: the n that
    agreed, plus the one that did not.

    Returns:
        ``(agreed, verified)`` -- divide for the rate, and report both, since
        the denominator is the whole point.
    """
    per_iter = stats.accepted_per_iteration
    agreed = sum(per_iter)
    verified = sum(n if n >= gamma else n + 1 for n in per_iter)
    return agreed, verified


def measure_width_sensitivity(model, prompt_ids, pool, widths=(2, 5, 9)) -> float:
    """How much the target's logits move when only the batch width changes.

    Row 0 of a width-`w` forward and a width-1 forward at the same absolute
    position are the same query attending the same keys. Only the batch
    dimension of the GEMMs differs, which changes tiling and accumulation
    order. Mathematically the answer is identical; in bf16 it need not be.

    This is the number every downstream tolerance should be derived from,
    because it is the size of the perturbation the engine unavoidably applies:
    it reads `p` from a width-(gamma+1) verification while target-only decoding
    reads it from width 1.

    Measured: **0.0 on Qwen2.5-0.5B, 0.25 on Qwen2.5-14B.** Not a property of
    speculative decoding -- a property of running one model at two batch
    widths, which every batching server does.
    """
    device = prompt_ids.device
    L = int(prompt_ids.numel())
    worst = 0.0
    for w in widths:
        feed = torch.cat([prompt_ids[L - 1:], torch.full((w - 1,), 100, dtype=torch.long, device=device)])

        wide_cache = pool.acquire(model, f"width-{w}-wide")
        forward_with_cache(model, wide_cache, prompt_ids[: L - 1], 0)
        wide = forward_with_cache(model, wide_cache, feed, L - 1)[0].float()

        narrow_cache = pool.acquire(model, f"width-{w}-narrow")
        forward_with_cache(model, narrow_cache, prompt_ids[: L - 1], 0)
        narrow = forward_with_cache(model, narrow_cache, feed[:1], L - 1)[-1].float()

        worst = max(worst, float((wide - narrow).abs().max()))
    return worst


def assert_matches_or_diverges_within_noise(
    target, prompt_ids, tokens, reference, vocab_size, pool, tokenizer, envelope, context
) -> float | None:
    """Equal outputs, or a first difference the arithmetic could have caused.

    Strict token equality is the natural bar and it is the one that fails, for
    a reason that is not about speculative decoding. The engine reads `p` from
    a width-(gamma+1) verification; target-only decoding reads it from a
    width-1 forward. On this target those differ by up to ``envelope`` purely
    from GEMM batch width (see :func:`measure_width_sensitivity`). Where the
    model's own top-1/top-2 margin is within that, greedy decoding can pick
    either token, and one flip redirects the whole sequence.

    So the bar is: identical, *or* parted at a position where the model's
    preference was smaller than the noise floor of computing it. A divergence
    at a decisive margin still fails, which is what a misindexed verification
    or a stale cache would produce -- those are wrong by far more than a few
    ulps.

    Returns the margin at the divergence, or None if the outputs are identical.
    """
    if tokens == reference:
        return None

    n = min(len(tokens), len(reference))
    i = next((k for k in range(n) if tokens[k] != reference[k]), n)

    cache = pool.acquire(target.model, "noise-check")
    prefix = torch.cat(
        [prompt_ids, torch.tensor(reference[:i], dtype=torch.long, device=prompt_ids.device)]
    )
    logits = align_vocab(forward_with_cache(target.model, cache, prefix, 0)[-1].float(), vocab_size)
    top2 = logits.topk(2).values
    margin = float(top2[0] - top2[1])

    assert margin <= envelope, (
        f"{context}: diverged at token {i} of {len(reference)} "
        f"({tokens[i:i + 1]} vs {reference[i:i + 1]}) where the target's top-1/top-2 margin "
        f"was {margin:.5f}, above the {envelope:.5f} batch-width noise floor. A gap that "
        f"decisive is a real disagreement about the distribution, not arithmetic.\n"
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
