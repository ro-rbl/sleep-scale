#!/usr/bin/env python3
"""shed job 3: Exp 8 — 12-task cross-model critic showdown (4b+8b vs 4b+14b, ~2h15m-2h45m)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.models import PhaseSpec
from sleep_scale.ollama_client import OllamaClient
from sleep_scale.runner import execute_run
from tasks.benchmark import TASKS

SUBSET_12 = (
    "slugify_unique", "roman_codec", "flatten_json", "csv_lite",
    "semver_range", "lru_ttl_cache", "interval_subtract", "rle_escape",
    "expr_eval", "glob_match", "cron_next", "topo_kahn_priority",
)

if __name__ == "__main__":
    selected = [t for t in TASKS if t.task_id in SUBSET_12]
    phases = [
        PhaseSpec(
            model="qwen3:4b-instruct-2507-q4_K_M",
            critic_model="qwen3:8b",
            critic_timeout=300.0,
            strategy="hybrid",
            max_attempts=6,
            label="4b+8b-critic | hybrid-6",
            temperature=0.25,
            num_ctx=8192,
            num_predict=3072,
            repeat_penalty=1.03,
            max_phase_seconds=80 * 60.0,
        ),
        PhaseSpec(
            model="qwen3:4b-instruct-2507-q4_K_M",
            critic_model="qwen2.5-coder:14b",
            critic_timeout=300.0,
            strategy="hybrid",
            max_attempts=6,
            label="4b+14b-critic | hybrid-6",
            temperature=0.25,
            num_ctx=8192,
            num_predict=3072,
            repeat_penalty=1.03,
            max_phase_seconds=85 * 60.0,
        ),
    ]
    execute_run(
        client=OllamaClient(),
        tasks=selected,
        phases=phases,
        out_dir=ROOT / "runs" / "exp8_12task_critics",
        budget_seconds=165 * 60.0,
        cooldown_seconds=2.0,
        save_traces=True,
    )
