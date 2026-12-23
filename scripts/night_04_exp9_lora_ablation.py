#!/usr/bin/env python3
"""shed job 4: Exp 9 — Domain LoRA vs Control ablation (plm-qwen3-4b-control vs aero-lora, ~45-65m)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.models import PhaseSpec
from sleep_scale.ollama_client import OllamaClient
from sleep_scale.runner import execute_run
from tasks.benchmark import TASKS

SUBSET_6 = (
    "slugify_unique", "roman_codec", "flatten_json",
    "csv_lite", "lru_ttl_cache", "interval_subtract",
)

if __name__ == "__main__":
    selected = [t for t in TASKS if t.task_id in SUBSET_6]
    phases = [
        PhaseSpec(
            model="plm-qwen3-4b-control:latest",
            strategy="hybrid",
            max_attempts=4,
            label="4b-control | hybrid-4",
            temperature=0.25,
            think=False,
            num_ctx=8192,
            num_predict=3072,
            repeat_penalty=1.03,
            critic_timeout=300.0,
            max_phase_seconds=32 * 60.0,
        ),
        PhaseSpec(
            model="plm-qwen3-4b-aero-lora:latest",
            strategy="hybrid",
            max_attempts=4,
            label="4b-aero-lora | hybrid-4",
            temperature=0.25,
            think=False,
            num_ctx=8192,
            num_predict=3072,
            repeat_penalty=1.03,
            critic_timeout=300.0,
            max_phase_seconds=32 * 60.0,
        ),
    ]
    execute_run(
        client=OllamaClient(),
        tasks=selected,
        phases=phases,
        out_dir=ROOT / "runs" / "exp9_lora_vs_control",
        budget_seconds=65 * 60.0,
        cooldown_seconds=2.0,
        save_traces=True,
    )
