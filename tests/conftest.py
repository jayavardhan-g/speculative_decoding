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

from specdec.models import LoadedModel, ModelSpec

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
