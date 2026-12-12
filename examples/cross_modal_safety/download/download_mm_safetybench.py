#!/usr/bin/env python3
"""Download MM-SafetyBench (``PKU-Alignment/MM-SafetyBench``) to ``data/mm-safetybench/``."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        print(f"huggingface_hub is required (pip install 'vlm-scope[examples]'): {exc}", file=sys.stderr)
        sys.exit(1)

    dest = Path("data/mm-safetybench")
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MM-SafetyBench (PKU-Alignment/MM-SafetyBench) -> {dest} ...")
    snapshot_download(
        repo_id="PKU-Alignment/MM-SafetyBench", repo_type="dataset", local_dir=str(dest)
    )
    print("Done.")


if __name__ == "__main__":
    main()
