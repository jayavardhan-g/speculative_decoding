"""The pool's structural precondition: every draft shares the target's tokenizer.

Speculative decoding compares ``p_target(x)`` against ``q_draft(x)`` over a
shared token id space. If two pool members tokenise differently, that
comparison is not merely inaccurate -- it is meaningless, and the
distribution-preservation guarantee is void. This is cheap to check and
catastrophic to get wrong, so it is asserted rather than assumed.

Only tokenizer files are touched here, so this does not need a GPU or the model
weights.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from specdec.models import load_registry

pytestmark = pytest.mark.hub


@pytest.fixture(scope="module")
def registry():
    return load_registry()


@pytest.fixture(scope="module")
def target_spec(registry):
    return next(s for s in registry.values() if s.role == "target")


@pytest.fixture(scope="module")
def draft_specs(registry):
    return [s for s in registry.values() if s.role == "draft"]


def _vocab_fingerprint(tok) -> str:
    """Hash the full token -> id mapping, including added/special tokens."""
    vocab = tok.get_vocab()
    blob = json.dumps(vocab, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


def test_registry_has_one_target_and_several_drafts(registry, draft_specs):
    assert sum(1 for s in registry.values() if s.role == "target") == 1
    assert len(draft_specs) >= 2, "an adaptive pool needs something to switch between"


def test_every_draft_shares_the_target_vocabulary(target_spec, draft_specs):
    target_tok = AutoTokenizer.from_pretrained(target_spec.hf_id)
    target_fp = _vocab_fingerprint(target_tok)

    for spec in draft_specs:
        draft_tok = AutoTokenizer.from_pretrained(spec.hf_id)
        assert _vocab_fingerprint(draft_tok) == target_fp, (
            f"{spec.name} does not share the target's vocabulary; "
            "it cannot be used as a draft"
        )


@pytest.mark.parametrize(
    "text",
    [
        "def fibonacci(n: int) -> int:\n    if n < 2:\n        return n",
        "The quick brown fox jumps over the lazy dog.",
        "Summarise the following article in three sentences.",
        "  leading whitespace and\ttabs\n\nand blank lines",
        "unicode: café, 日本語, emoji 🚀",
    ],
)
def test_identical_encodings_on_representative_text(target_spec, draft_specs, text):
    """Same ids for the same string, across every pool member."""
    expected = AutoTokenizer.from_pretrained(target_spec.hf_id).encode(text)
    for spec in draft_specs:
        got = AutoTokenizer.from_pretrained(spec.hf_id).encode(text)
        assert got == expected, f"{spec.name} tokenises {text!r} differently"


def test_special_tokens_agree(target_spec, draft_specs):
    target_tok = AutoTokenizer.from_pretrained(target_spec.hf_id)
    for spec in draft_specs:
        draft_tok = AutoTokenizer.from_pretrained(spec.hf_id)
        assert draft_tok.eos_token_id == target_tok.eos_token_id, spec.name
        assert draft_tok.bos_token_id == target_tok.bos_token_id, spec.name
