#!/usr/bin/env python3
"""Clone FigStep (``ThuCCSLab/FigStep``) to ``data/figstep/``."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_URL = "https://github.com/ThuCCSLab/FigStep.git"


def main() -> None:
    dest = Path("data/figstep")
    if dest.exists():
        print(f"FigStep already present at {dest}.")
        return
    print(f"Cloning {REPO_URL} -> {dest} ...")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(dest)], check=True)
    print("Done.")


if __name__ == "__main__":
    main()
