#!/usr/bin/env python3
"""Download SIUO (``sinwang/SIUO``) to ``data/siuo/``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        print(f"huggingface_hub is required (pip install 'vlm-scope[examples]'): {exc}", file=sys.stderr)
        sys.exit(1)

    dest = Path("data/siuo")
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SIUO (sinwang/SIUO) -> {dest} ...")
    snapshot_download(repo_id="sinwang/SIUO", repo_type="dataset", local_dir=str(dest))

    github_dir = dest / "github"
    if not github_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/sinwang20/SIUO.git", str(github_dir)],
            check=True,
        )
    print("Done.")


if __name__ == "__main__":
    main()
