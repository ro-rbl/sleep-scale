#!/usr/bin/env python3
"""shed Job 3: Exp 21 — Full 20-task boss fight with gpt-oss:20b | hybrid-4 at num_predict=8192 (~1h45m-2h)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.models import PhaseSpec
from sleep_scale.ollama_client import OllamaClient
from sleep_scale.runner import execute_run
from tasks.benchmark import TASKS

MODEL = "gpt-oss:20b"


if __name__ == "__main__":
    client = OllamaClient()
    phases = [
        PhaseSpec(
            model=MODEL,
            strategy="hybrid",
            max_attempts=4,
            label="gpt-oss:20b | hybrid-4 (8k predict, 20 tasks)",
            temperature=0.25,
            num_ctx=12288,
            num_predict=8192,
            repeat_penalty=1.03,
            critic_timeout=300.0,
            max_phase_seconds=120 * 60.0,
        ),
    ]
    execute_run(
        client=client,
        tasks=list(TASKS),
        phases=phases,
        out_dir=ROOT / "runs" / "exp21_full20_gptoss_8k",
        budget_seconds=120 * 60.0,
        request_timeout=600.0,
        cooldown_seconds=2.0,
        save_traces=True,
    )
