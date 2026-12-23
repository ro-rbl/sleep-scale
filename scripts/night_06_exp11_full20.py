#!/usr/bin/env python3
"""shed job 6: Exp 11 — Full 20-task scaling curve with 4b+8b-critic | hybrid-4 (~75-90m)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.models import PhaseSpec
from sleep_scale.ollama_client import OllamaClient
from sleep_scale.runner import execute_run
from tasks.benchmark import TASKS

if __name__ == "__main__":
    phases = [
        PhaseSpec(
            model="qwen3:4b-instruct-2507-q4_K_M",
            critic_model="qwen3:8b",
            critic_timeout=300.0,
            strategy="hybrid",
            max_attempts=4,
            label="4b+8b-critic | hybrid-4 (all 20)",
            temperature=0.25,
            num_ctx=8192,
            num_predict=3072,
            repeat_penalty=1.03,
            max_phase_seconds=90 * 60.0,
        ),
    ]
    execute_run(
        client=OllamaClient(),
        tasks=list(TASKS),
        phases=phases,
        out_dir=ROOT / "runs" / "exp11_full20_4b_8b",
        budget_seconds=90 * 60.0,
        cooldown_seconds=2.0,
        save_traces=True,
    )
