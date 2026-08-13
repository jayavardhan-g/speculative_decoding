# Adaptive Speculative Decoding

An inference engine that keeps several candidate draft models resident and
switches between them at runtime, driven by live acceptance-rate statistics,
instead of committing to one fixed draft.

Standard speculative decoding has a single small draft model propose `γ` tokens
that a larger target model then verifies in one parallel forward pass. It is
exact — the output distribution is identical to running the target alone — but
its *speedup* depends entirely on how often the draft guesses right, and that
acceptance rate swings hard across domains. A draft that is excellent on code
can be mediocre on open-ended chat. This project makes the draft choice a
runtime decision rather than a deployment-time one.

## Status

**Phase 0 — fixed-draft baseline.** Correct single-draft speculative decoding,
plus the target-only reference it is verified against. Adaptive switching is
Phase 2.

## The correctness property

Speculative decoding must never change the output distribution — it only
changes speed. Everything here is built around keeping that true and proving it.

At a given position let `p` be the target's next-token distribution and `q` the
draft's. Draw `x ~ q`, accept it with probability `min(1, p(x)/q(x))`, and on
rejection emit a fresh draw from the normalised residual `(p - q)₊`. Then:

```
P(emit x) = q(x)·min(1, p(x)/q(x))  +  P(reject)·(p(x) - q(x))₊ / Z
          = min(p(x), q(x))         +  (p(x) - q(x))₊
          = p(x)
```

since `Z = Σ_y (p(y) - q(y))₊ = 1 - Σ_y min(p(y), q(y)) = P(reject)`.

The result holds for *any* `q`, which is why a poor draft costs throughput but
never correctness. Two things can still break it in practice, and both are
guarded in code:

- **`p` not being the distribution the baseline would have sampled from.** A
  mismatched temperature, a missing top-p warper, or a different vocabulary
  width silently changes what you are sampling from. Every path — baseline,
  draft proposal, verification — goes through the same `logits_to_probs` and
  the same canonical vocabulary, so the two cannot drift apart.
- **Stale KV cache after a rejection.** Rejected proposals leave K/V entries for
  tokens that are not part of the sequence; they must be rolled back before the
  next iteration (`cache_utils.crop_cache`).

### The canonical vocabulary

Pool members have different embedding widths even with byte-identical
tokenizers — Qwen2.5-7B pads to 152064, the drafts to 151936, against a real
tokenizer of ~151665 tokens. The surplus rows decode to no token but still
carry finite logits, hence nonzero probability.

The engine projects every model onto the pool's **narrowest** width. Narrowing
rather than widening is forced: whatever the target emits gets fed back into
the draft on the next iteration, so if the target could sample an id past the
draft's embedding, the draft would raise `IndexError` mid-generation. This is a
real bug, not a hypothetical — it surfaced the first time the engine ran.

Truncation does alter the target's distribution, by deleting ids that decode to
nothing. It remains exact against the baseline because the canonical width is a
property of the engine and the baseline applies the identical projection
(`generate_baseline(..., vocab_size=decoder.vocab_size)`).

## Layout

```
src/specdec/
  sampling.py      canonical logits -> probs; shared by every path
  cache_utils.py   positioned forward passes and KV rollback
  baseline.py      target-only decoding — the correctness reference
  speculative.py   the accept/reject kernel and the fixed-draft engine
  models.py        pool registry and loading
configs/models.yaml   the model pool
scripts/              weight download, side-by-side demo
tests/                see "Tests" below
```

## The model pool

| role | model | note |
|---|---|---|
| target | `Qwen2.5-7B-Instruct` | |
| draft | `Qwen2.5-1.5B-Instruct` | general, higher acceptance, costlier proposals |
| draft | `Qwen2.5-0.5B-Instruct` | general, cheaper proposals, lower acceptance |
| draft | `Qwen2.5-Coder-1.5B-Instruct` | code-specialised |

Every draft must share the target's tokenizer exactly — the accept/reject test
compares `p(x)` and `q(x)` over a common token id space, so differing
tokenisation makes the comparison meaningless rather than merely inaccurate.
`tests/test_pool_compat.py` asserts this rather than trusting it.

The Qwen2.5 family was picked because it is the one readily available stack that
offers both axes this project needs: a size ladder (the capability/latency
tradeoff) *and* a domain-specialised sibling on the same tokenizer, so
acceptance rate genuinely varies by domain and Phase 2's switching has something
real to exploit.

## Tests

| file | what it pins down |
|---|---|
| `test_verify_kernel.py` | the accept/reject rule emits `p`, on synthetic distributions, at 60k samples |
| `test_engine_correctness.py` | the engine around it: cache indexing, rollback, vocab alignment, iteration chaining |
| `test_sampling.py` | the shared warper path |
| `test_pool_compat.py` | every draft shares the target's tokenizer |
| `test_real_models.py` | the same guarantees on real Qwen2.5 weights in bf16 (`-m gpu`) |

The statistical tests run against tiny randomly-initialised models rather than
the real pool. That is deliberate: distribution equality needs tens of thousands
of samples to have any power, and a 7B model gives you a few dozen. The toy
models exercise identical engine code at a sample count where a broken
verification rule actually fails.

Greedy decoding gives a second, sharper check — with `p` a point mass the whole
scheme collapses to "accept iff the draft guessed the argmax", so speculative
output must equal target-only output *token for token*. That catches cache and
indexing bugs immediately, which the statistical tests would only see as drift.

See `SETUP.md` for environment and how to run.
