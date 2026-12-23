#!/usr/bin/env python3
"""shed job 2: Exp 7 — 4b+8b-critic | hybrid-6 (refined no-blind-R4, rp=1.03, 300s, ~40-55m)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.cli import main

TASKS_6 = "slugify_unique,roman_codec,flatten_json,csv_lite,lru_ttl_cache,interval_subtract"

if __name__ == "__main__":
    raise SystemExit(
        main([
            "run",
            "--custom-model", "qwen3:4b-instruct-2507-q4_K_M",
            "--critic-model", "qwen3:8b",
            "--critic-timeout", "300",
            "--strategy", "hybrid",
            "--max-attempts", "6",
            "--label", "4b+8b-critic | hybrid-6-v2",
            "--temperature", "0.25",
            "--num-ctx", "8192",
            "--num-predict", "3072",
            "--repeat-penalty", "1.03",
            "--tasks", TASKS_6,
            "--budget", "55m",
            "--save-traces",
            "--out", str(ROOT / "runs" / "exp7_4b_8b_hybrid_v2"),
        ])
    )
