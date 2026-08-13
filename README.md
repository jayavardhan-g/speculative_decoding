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

Phase 0 finished correct but *slower than the baseline*, for a reason that had
nothing to do with the algorithm — see [Making it actually
faster](#making-it-actually-faster). Fixing that came first, because a
controller that switches between drafts is pointless while there is no speedup
for it to be adaptive about.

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

## Making it actually faster

Phase 0 ended correct and **0.88x** — slower than just running the target. The
algorithm was fine: acceptance sat at 0.84–0.92 and target forwards dropped
4.3x. The cost model around it was wrong.

Measured forward-pass cost at batch size 1, divided by layer count:

| model | layers | eager ms | **eager ms/layer** | compiled ms | **compiled ms/layer** |
|---|---|---|---|---|---|
| Qwen2.5-14B (target) | 48 | 39.02 | 0.813 | 10.73 | 0.224 |
| Qwen2.5-1.5B | 28 | 22.61 | 0.808 | 2.74 | 0.098 |
| Qwen2.5-0.5B | 24 | 19.68 | 0.820 | 1.69 | 0.070 |
| Qwen2.5-Coder-1.5B | 28 | 22.53 | 0.805 | 2.74 | 0.098 |

Read the eager `ms/layer` column: **0.813, 0.808, 0.820, 0.805**. Flat, across
models spanning 28x in parameter count. Latency was `n_layers × a constant`
and did not notice model *size* at all, because the GPU was idle between kernel
launches and the wall clock was Python dispatch. A 0.5B draft cost as much per
call as the 7B target it was supposed to be cheaply approximating, and
speculation cannot win when `draft_cost ≈ target_cost`.

Compiling the decode step with `torch.compile(mode="reduce-overhead")` replays
it as a single CUDA graph, collapsing hundreds of launches into one. The
compiled `ms/layer` column varies with model size — which is what it should
have done all along — and the target/draft ratio is finally real. Two
structural changes were needed to make the capture legal, and they are why
`cache_utils` looks the way it does:

- **Static K/V addresses.** A graph is bound to the tensors it recorded
  against, so the cache is a preallocated `StaticCache` reused across calls,
  not a `DynamicCache` that reallocates every step. Rollback then becomes a
  counter reset with *no data movement*: rejected K/V is left in place, which
  is sound because the next forward overwrites it and causal masking hides
  whatever is beyond. That argument is load-bearing, so
  `test_static_cache.py` checks it by poisoning the cache with out-of-range
  values and requiring bit-identical results.
- **Static shapes.** One graph per input width, so the decode loop is arranged
  to use a small fixed set: `γ+1` for verification (prefill is split out of the
  first verify to guarantee this), 1 for draft steps and the baseline, and 2
  for the draft step that catches up after a fully-accepted iteration. Prefill
  is whatever the prompt is, so it stays eager. `decode_shapes` declares the
  set and a test checks the loop actually uses it — a width used but not
  captured silently runs eager, and the speedup just fails to appear.

The draft/target depth ratio matters too, which is why the default target moved
from the 7B to the **14B**: 48 layers against the 0.5B's 24, where the 7B had
28 against 28.

### What exactness costs in bf16

There is one more way to break the guarantee that is worth spelling out,
because it is invisible until it isn't.

At 14B in bf16 the logits contain **exact ties** — two different token ids
landing on the identical value, with `argmax` picking whichever id is lower.
bf16 carries about three decimal digits of mantissa, so this is common rather
than exotic. A rejection traced during development, from a model drafting for
*itself* and therefore obliged to accept everything:

```
target top1-top2 gap = 0.00000
p at the two contested ids: 19.25000 / 19.25000    <- tie
q at the two contested ids: 19.12500 / 19.00000    <- broken the other way
```

Greedy decoding is therefore exquisitely sensitive. Perturb one logit by a
single ulp — a different kernel, a different batch width, a different
vocabulary truncation — and the token flips, which redirects everything after
it. So the guarantee the engine needs is not "close enough", it is:

> the target's width-1 forward must equal row `j` of its width-`γ+1`
> verification pass, **bit for bit**

because the baseline reads its distribution from the former and the engine from
the latter. `tests/test_real_models.py` checks that property directly rather
than inferring it from generated text, which can only tell you that something
diverged, never which side moved.

None of this threatens the *sampled* path, where the accept/reject rule is
exact for any `q` and a disagreeing draft costs a target pass rather than
correctness. It is specifically greedy decoding, where `p` collapses to a point
mass, that turns a one-ulp difference into a different sentence.

## Performance: where things actually stand

Correctness is done. Speed is not: **speculative decoding is currently 0.82-0.92x
the baseline** — slower — on every draft in the pool. The cause is measured, not
guessed (`scripts/profile_overhead.py`).

Forward-pass cost divided by layer count, batch 1, H200, bf16:

| model | layers | ms/forward | ms per layer |
|---|---|---|---|
| Qwen2.5-7B (target) | 28 | 18.31 | 0.654 |
| Qwen2.5-1.5B | 28 | 17.86 | 0.638 |
| Qwen2.5-0.5B | 24 | 15.37 | 0.640 |
| Qwen2.5-Coder-1.5B | 28 | 17.87 | 0.638 |

Forward time is `layers x 0.64 ms` and does not care about model *width*. The
decode loop is bound by per-layer kernel-launch and Python dispatch overhead,
with the GPU mostly idle. Two consequences:

- Qwen2.5-1.5B has **the same 28 layers as the 7B target**, so a draft call
  costs the same as a target call. Speculation cannot win when that is true —
  it needs `draft_cost << target_cost`.
- Per iteration: 4 draft forwards (71.6 ms) + one verify (21.5 ms) = 93 ms for
  ~4.4 tokens = 21 ms/token, against a baseline of 18.3 ms/token. Predicted
  0.87x, measured 0.88x.

Acceptance rates are healthy (0.84-0.92) and target forwards drop 4.3x
(129 → 30), so the *algorithm* is doing its job. The wall clock does not follow
because the cost model is wrong on this stack, not because the speculation is
ineffective.

Corroboration that this is overhead rather than compute: the target's 5-token
verification costs 21.5 ms against 18.3 ms for one token — 5x the arithmetic for
1.17x the time. Sampling is nowhere near the critical path (`multinomial`
0.09 ms, `verify_and_correct` 0.04 ms).

Anything measured here must be warmed up first. A cold first pass reports the
baseline at 17.5 tok/s against a steady-state 54.2 tok/s, which is enough to
invert the conclusion entirely.

## Layout

```
src/specdec/
  sampling.py      canonical logits -> probs; shared by every path
  cache_utils.py   positioned forwards, KV rollback, one cache per model
  compile_utils.py capturing the fixed-shape decode step as a CUDA graph
  baseline.py      target-only decoding — the correctness reference
  speculative.py   the accept/reject kernel and the fixed-draft engine
  models.py        pool registry and loading
configs/models.yaml   the model pool
scripts/              weight download, side-by-side demo, overhead profiler
tests/                see "Tests" below
```

## The model pool

| role | model | layers | note |
|---|---|---|---|
| target | `Qwen2.5-14B-Instruct` | 48 | default |
| target | `Qwen2.5-7B-Instruct` | 28 | small-target comparison |
| draft | `Qwen2.5-1.5B-Instruct` | 28 | general, higher acceptance, costlier proposals |
| draft | `Qwen2.5-0.5B-Instruct` | 24 | general, cheaper proposals, lower acceptance |
| draft | `Qwen2.5-Coder-1.5B-Instruct` | 28 | code-specialised |

The layer column is there because it turned out to matter more than parameter
count — see below.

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
| `test_static_cache.py` | the preallocated backend is indistinguishable from the growable one, including rollback |
| `test_pool_compat.py` | every draft shares the target's tokenizer |
| `test_real_models.py` | the eager guarantees on real Qwen2.5 weights in bf16 (`-m gpu`) |
| `test_compiled_correctness.py` | what survives CUDA-graph capture, and what doesn't (`-m gpu`) |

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
