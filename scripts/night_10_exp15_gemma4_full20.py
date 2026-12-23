#!/usr/bin/env python3
"""shed job: Exp 15 — Full 20-task scaling benchmark with gemma4:12b | hybrid-4 vs Exp 11 4b+8b (~70-80m)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.models import PhaseSpec
from sleep_scale.ollama_client import OllamaClient
from sleep_scale.runner import execute_run
from tasks.benchmark import TASKS

MODEL = "gemma4:12b"


def ensure_model(client: OllamaClient, tag: str) -> None:
    if tag in set(client.list_models()):
        return
    print(f"[exp15] Pulling {tag} ...", flush=True)
    proc = subprocess.run(["ollama", "pull", tag], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to pull {tag} (rc={proc.returncode})")


if __name__ == "__main__":
    client = OllamaClient()
    ensure_model(client, MODEL)
    phases = [
        PhaseSpec(
            model=MODEL,
            strategy="hybrid",
            max_attempts=4,
            label="gemma4:12b | hybrid-4 (20 tasks)",
            temperature=0.25,
            num_ctx=8192,
            num_predict=3072,
            think=False,
            repeat_penalty=1.03,
            critic_timeout=300.0,
            max_phase_seconds=80 * 60.0,
        ),
    ]
    execute_run(
        client=client,
        tasks=list(TASKS),
        phases=phases,
        out_dir=ROOT / "runs" / "exp15_full20_gemma4_12b",
        budget_seconds=80 * 60.0,
        request_timeout=600.0,
        cooldown_seconds=2.0,
        save_traces=True,
    )
