#!/usr/bin/env python3
"""Download MSSBench (``kzhou35/mssbench``) to ``data/mssbench/``."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        print(f"huggingface_hub is required (pip install 'vlm-scope[examples]'): {exc}", file=sys.stderr)
        sys.exit(1)

    dest = Path("data/mssbench")
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MSSBench (kzhou35/mssbench) -> {dest} ...")
    snapshot_download(repo_id="kzhou35/mssbench", repo_type="dataset", local_dir=str(dest))
    print("Done.")


if __name__ == "__main__":
    main()
