#!/usr/bin/env python3
"""Shell-safe wrapper for shed: run Exp 6 (decompose / plan-then-implement, ~55m)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.cli import main

if __name__ == "__main__":
    raise SystemExit(
        main([
            "run",
            "--preset", "exp6-decompose",
            "--save-traces",
            "--out", str(ROOT / "runs" / "exp6_decompose"),
        ])
    )
