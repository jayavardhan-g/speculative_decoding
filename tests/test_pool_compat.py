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

import pytest
from transformers import AutoTokenizer

from specdec.models import default_target_name, load_registry

pytestmark = pytest.mark.hub


@pytest.fixture(scope="module")
def registry():
    return load_registry()


@pytest.fixture(scope="module")
def target_spec(registry):
    """The target ``load_model("target")`` actually resolves to.

    Resolved through ``default_target`` rather than by taking the first entry
    with role "target": the pool declares more than one, and picking whichever
    came first in the file would silently check the drafts against a target the
    engine never loads.
    """
    return registry[default_target_name()]


@pytest.fixture(scope="module")
def target_specs(registry):
    return [s for s in registry.values() if s.role == "target"]


@pytest.fixture(scope="module")
def draft_specs(registry):
    return [s for s in registry.values() if s.role == "draft"]


def _vocab_fingerprint(tok) -> str:
    """Hash the full token -> id mapping, including added/special tokens."""
    vocab = tok.get_vocab()
    blob = json.dumps(vocab, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


def test_registry_resolves_a_default_target_and_several_drafts(target_spec, draft_specs):
    """The pool declares more than one target on purpose.

    An earlier version asserted there was exactly one, which stopped being true
    when the 7B was kept as the small-target comparison point and the default
    moved to the 14B. What actually has to hold is that ``default_target``
    names a real target, which ``default_target_name`` validates.
    """
    assert target_spec.role == "target"
    assert len(draft_specs) >= 2, "an adaptive pool needs something to switch between"


def test_every_draft_shares_every_target_vocabulary(target_specs, draft_specs):
    """Checked against *every* declared target, not just the default one.

    Any target in the registry can be loaded -- ``default_target`` is one line
    of YAML away from changing -- so a draft that matched only the current
    default would void the guarantee the moment someone switched it.
    """
    fingerprints = {
        spec.name: _vocab_fingerprint(AutoTokenizer.from_pretrained(spec.hf_id))
        for spec in target_specs
    }
    assert len(set(fingerprints.values())) == 1, (
        f"the declared targets do not agree with each other: {fingerprints}"
    )
    target_fp = next(iter(fingerprints.values()))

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
