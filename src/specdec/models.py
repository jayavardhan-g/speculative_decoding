"""Model registry and loading.

Phase 0 uses a single fixed draft; the registry already carries the whole pool
so Phase 2's controller has something to select from without a refactor.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"


@dataclass(frozen=True)
class ModelSpec:
    """One entry in the model pool."""

    name: str
    hf_id: str
    role: str  # "target" | "draft"
    note: str = ""


@dataclass
class LoadedModel:
    spec: ModelSpec
    model: torch.nn.Module
    vocab_size: int  # embedding width, which is not always len(tokenizer)

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def n_layers(self) -> int:
        """Decoder depth.

        Worth having to hand: at batch size 1 an uncompiled forward costs
        roughly ``n_layers x (per-layer launch overhead)`` and barely notices
        hidden size, so this -- not parameter count -- predicts whether a
        draft/target pairing can pay off before compilation.
        """
        return int(self.model.config.get_text_config().num_hidden_layers)


@functools.lru_cache(maxsize=1)
def load_registry(path: Path = CONFIG_PATH) -> dict[str, ModelSpec]:
    raw = yaml.safe_load(path.read_text())
    specs = {}
    for key, role in (("targets", "target"), ("drafts", "draft")):
        entries = raw[key]
        if isinstance(entries, dict):
            entries = [entries]
        for entry in entries:
            spec = ModelSpec(
                name=entry["name"],
                hf_id=entry["hf_id"],
                role=role,
                note=entry.get("note", ""),
            )
            specs[spec.name] = spec
    return specs


@functools.lru_cache(maxsize=1)
def default_target_name(path: Path = CONFIG_PATH) -> str:
    """Name of the target ``load_model("target")`` resolves to."""
    name = yaml.safe_load(path.read_text())["default_target"]
    spec = load_registry(path).get(name)
    if spec is None or spec.role != "target":
        raise ValueError(f"default_target {name!r} is not one of the declared targets")
    return name


def get_spec(name: str) -> ModelSpec:
    registry = load_registry()
    if name not in registry:
        raise KeyError(f"unknown model {name!r}; known: {sorted(registry)}")
    return registry[name]


def load_tokenizer(name: str = "target") -> AutoTokenizer:
    """Load the shared tokenizer.

    The whole pool is tokenizer-identical by construction (verified in
    ``tests/test_pool_compat.py``), so which member we load it from does not
    matter -- but defaulting to the target keeps the intent obvious.
    """
    spec = get_spec(name) if name != "target" else _target_spec()
    return AutoTokenizer.from_pretrained(spec.hf_id)


def _target_spec() -> ModelSpec:
    return load_registry()[default_target_name()]


def load_model(
    name: str,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> LoadedModel:
    """Load one pool member in eval mode on ``device``."""
    spec = _target_spec() if name == "target" else get_spec(name)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(device)
    model.eval()
    model.config.use_cache = True
    return LoadedModel(spec=spec, model=model, vocab_size=model.get_output_embeddings().out_features)
