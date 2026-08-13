# Setup

## Environment

| | |
|---|---|
| Conda env name | `speculative_decoding` |
| Python | 3.11.15 |
| Env path | `/data/jayavardhan/tools/conda-envs/speculative_decoding` |
| Created with | `mamba create -n speculative_decoding python=3.11 -y` |

```bash
mamba create -n speculative_decoding python=3.11 -y
conda activate speculative_decoding
pip install -e ".[dev]"
```

`pip install -e .` puts `specdec` on the path from `src/`; the tests import it
as an installed package.

## Model weights

The pool is declared in `configs/models.yaml`. Fetch it with:

```bash
python scripts/download_models.py
```

Roughly 22 GB total (7B target plus three sub-2B drafts). On this machine
`HF_HOME` already points at `/mnt/warm_storage/jayavardhan/tools/huggingface`,
which is where the weights land — **not** the project directory, and not `/data`.

## GPU

Single GPU, bf16, batch size 1. The pool is small enough that the target and
all three drafts fit resident on one H200 simultaneously (~22 GB of weights
plus KV cache), which is what Phase 2's runtime switching needs.

Pick a free GPU before running anything:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
export CUDA_VISIBLE_DEVICES=<index>
```

## Running the tests

```bash
pytest                      # fast: kernel + engine correctness on tiny models
pytest -m slow              # adds the statistical distribution tests
pytest -m hub               # tokenizer compatibility across the pool
pytest -m gpu               # real Qwen2.5 weights, needs a GPU
```

The default run needs neither a GPU nor any downloaded weights: the heavy
correctness tests deliberately use tiny randomly-initialised models so they can
draw enough samples to have real statistical power.
