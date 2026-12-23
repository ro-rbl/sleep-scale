#!/usr/bin/env python3
"""shed job: Exp 19 — Full 20-task scaling benchmark with gpt-oss:20b | hybrid-4 (~55-75m)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.models import PhaseSpec
from sleep_scale.ollama_client import OllamaClient
from sleep_scale.runner import execute_run
from tasks.benchmark import TASKS

MODEL = "gpt-oss:20b"


def ensure_model(client: OllamaClient, tag: str) -> None:
    if tag in set(client.list_models()):
        return
    print(f"[exp19] Pulling {tag} ...", flush=True)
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
            label="gpt-oss:20b | hybrid-4 (20 tasks)",
            temperature=0.25,
            num_ctx=8192,
            num_predict=4096,
            repeat_penalty=1.03,
            critic_timeout=300.0,
            max_phase_seconds=75 * 60.0,
        ),
    ]
    execute_run(
        client=client,
        tasks=list(TASKS),
        phases=phases,
        out_dir=ROOT / "runs" / "exp19_full20_gpt_oss_20b",
        budget_seconds=75 * 60.0,
        request_timeout=600.0,
        cooldown_seconds=2.0,
        save_traces=True,
    )
