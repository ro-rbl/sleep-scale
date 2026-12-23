#!/usr/bin/env python3
"""shed job 1: Clean Exp 5 v2 — 4b+14b-critic | hybrid-6 (rp=1.03, critic_timeout=300s, ~50-65m)."""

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
            "--critic-model", "qwen2.5-coder:14b",
            "--critic-timeout", "300",
            "--strategy", "hybrid",
            "--max-attempts", "6",
            "--label", "4b+14b-critic | hybrid-6",
            "--temperature", "0.25",
            "--num-ctx", "8192",
            "--num-predict", "3072",
            "--repeat-penalty", "1.03",
            "--tasks", TASKS_6,
            "--budget", "65m",
            "--save-traces",
            "--out", str(ROOT / "runs" / "exp5_v2_4b_14b_critic"),
        ])
    )
