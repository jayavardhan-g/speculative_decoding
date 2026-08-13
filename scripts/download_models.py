#!/usr/bin/env python
"""Fetch every model in the pool into the HuggingFace cache.

Downloads are driven off configs/models.yaml so the pool is defined in exactly
one place. Safe to re-run: already-cached files are skipped.
"""

from __future__ import annotations

import argparse
import sys

from huggingface_hub import snapshot_download

from specdec.models import load_registry

# Skip the duplicate weight formats HF ships alongside safetensors.
IGNORE = ["*.pth", "*.bin", "*.msgpack", "*.h5", "original/*"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", nargs="*", help="pool member names to fetch (default: all)"
    )
    args = parser.parse_args()

    registry = load_registry()
    names = args.only or list(registry)

    for name in names:
        spec = registry[name]
        print(f"[{spec.role:6}] {name:22} <- {spec.hf_id}", flush=True)
        path = snapshot_download(spec.hf_id, ignore_patterns=IGNORE)
        print(f"           cached at {path}", flush=True)

    print(f"\n{len(names)} model(s) ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
