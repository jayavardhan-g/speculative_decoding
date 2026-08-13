"""Canonical logits -> probability path.

Every code path that turns logits into a next-token distribution goes through
this module: the target-only baseline, the draft proposal step, and the
verification step.  That is deliberate.  Speculative decoding is only
distribution-preserving if the ``p`` used in the accept/reject test is *bit for
bit* the distribution the target model would have sampled from on its own, so
sharing one implementation makes that a structural property rather than a
coincidence that drifts apart on the next edit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

NEG_INF = float("-inf")


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling parameters. ``temperature == 0`` means greedy (argmax)."""

    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0

    def __post_init__(self) -> None:
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")


def align_vocab(logits: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Project ``logits`` onto a common vocabulary of width ``vocab_size``.

    Checkpoints in the same family can have different *embedding matrix* widths
    even when their tokenizers are byte-identical: Qwen2.5-7B pads its
    embedding to 152064 while the 0.5B/1.5B drafts pad to 151936, against a
    real tokenizer of ~151665 tokens.  The surplus rows correspond to no token
    at all, but an untrained embedding row still emits some finite logit, so
    they carry nonzero probability and cannot simply be ignored.

    The pool therefore agrees on a canonical width -- the *narrowest* embedding
    in the pool -- and every model's logits are projected onto it, truncating
    anything wider.  Narrowing rather than widening is forced: if the target
    kept its full 152064 and sampled one of the surplus ids, that id would be
    fed straight into a draft whose embedding has no such row, and the draft
    would raise ``IndexError`` mid-generation.

    Truncation does technically alter the target's distribution, by removing
    ids that decode to nothing.  It stays exact against the baseline because
    the baseline applies the identical projection -- the canonical width is a
    property of the engine, not of one path through it.
    """
    width = logits.shape[-1]
    if width == vocab_size:
        return logits
    if width > vocab_size:
        return logits[..., :vocab_size]
    pad = logits.new_full((*logits.shape[:-1], vocab_size - width), NEG_INF)
    return torch.cat([logits, pad], dim=-1)


def logits_to_probs(logits: torch.Tensor, cfg: SamplingConfig) -> torch.Tensor:
    """Apply temperature / top-k / top-p and return a normalised distribution.

    Shape ``(..., V)`` in, ``(..., V)`` out, always float32.  Warper order
    matches HuggingFace's default (temperature, then top-k, then top-p) so the
    baseline here is comparable to ``model.generate``.
    """
    logits = logits.float()

    if cfg.is_greedy:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return probs

    logits = logits / cfg.temperature

    if cfg.top_k is not None:
        k = min(cfg.top_k, logits.shape[-1])
        kth = torch.topk(logits, k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, NEG_INF)

    if cfg.top_p is not None and cfg.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        # Keep the minimal prefix whose cumulative mass reaches top_p. Using the
        # *exclusive* cumsum keeps the token that crosses the threshold, and the
        # top-1 token is always kept even if it alone exceeds top_p.
        exclusive_cum = sorted_probs.cumsum(dim=-1) - sorted_probs
        drop_sorted = exclusive_cum >= cfg.top_p
        drop_sorted[..., 0] = False
        drop = drop_sorted.scatter(-1, sorted_idx, drop_sorted)
        logits = logits.masked_fill(drop, NEG_INF)

    return torch.softmax(logits, dim=-1)


def _generator_device(generator: torch.Generator | None) -> torch.device | None:
    return None if generator is None else generator.device


def sample_from_probs(
    probs: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Draw one token id from a ``(V,)`` distribution. Returns a 0-d LongTensor.

    A ``Generator`` is bound to a device, and torch refuses to use a CPU
    generator on CUDA tensors. Rather than making every caller keep the two in
    sync, a mismatch is resolved by drawing on the generator's device: it costs
    one scalar transfer and keeps a seeded run reproducible regardless of where
    the model happens to live.
    """
    gen_device = _generator_device(generator)
    if gen_device is not None and gen_device.type != probs.device.type:
        token = torch.multinomial(probs.to(gen_device), num_samples=1, generator=generator)
        return token.squeeze(-1).to(probs.device)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def uniform_scalar(
    generator: torch.Generator | None = None, device: torch.device | None = None
) -> float:
    """Draw one U[0, 1) value as a Python float.

    Returned as a float rather than a tensor so callers can compare it against
    values living on any device without tripping over a device mismatch.
    """
    gen_device = _generator_device(generator) or device or torch.device("cpu")
    return float(torch.rand((), generator=generator, device=gen_device))
