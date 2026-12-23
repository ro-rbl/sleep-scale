#!/usr/bin/env python3
"""Shell-safe wrapper for shed: resume Exp 3 4b-inst | hybrid-6 (Rounds 2-6)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.cli import main

TASKS = (
    "slugify_unique,roman_codec,flatten_json,csv_lite,"
    "semver_range,lru_ttl_cache,interval_subtract,rle_escape,"
    "expr_eval,glob_match,cron_next,topo_kahn_priority"
)

if __name__ == "__main__":
    raise SystemExit(
        main([
            "run",
            "--custom-model", "qwen3:4b-instruct-2507-q4_K_M",
            "--strategy", "hybrid",
            "--max-attempts", "6",
            "--label", "4b-inst | hybrid-6",
            "--temperature", "0.25",
            "--num-ctx", "8192",
            "--num-predict", "3072",
            "--repeat-penalty", "1.12",
            "--tasks", TASKS,
            "--budget", "90m",
            "--save-traces",
            "--out", str(ROOT / "runs" / "exp3"),
        ])
    )
