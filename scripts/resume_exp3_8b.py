#!/usr/bin/env python3
"""Shell-safe wrapper for shed: resume Exp 3 8b-fast | hybrid-4 (Rounds 2-4)."""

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
            "--custom-model", "qwen3:8b",
            "--strategy", "hybrid",
            "--max-attempts", "4",
            "--label", "8b-fast | hybrid-4",
            "--temperature", "0.25",
            "--no-think",
            "--num-ctx", "8192",
            "--num-predict", "3072",
            "--repeat-penalty", "1.12",
            "--tasks", TASKS,
            "--budget", "75m",
            "--save-traces",
            "--out", str(ROOT / "runs" / "exp3"),
        ])
    )
