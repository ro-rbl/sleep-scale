#!/usr/bin/env python3
"""shed job: Exp 14 — Cross-family 4b-instruct + gemma4:12b critic | hybrid-6 on Exp 7 6-task suite (~40-50m)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sleep_scale.models import PhaseSpec
from sleep_scale.ollama_client import OllamaClient
from sleep_scale.runner import execute_run
from tasks.benchmark import TASKS

TASKS_6 = (
    "slugify_unique",
    "roman_codec",
    "flatten_json",
    "csv_lite",
    "lru_ttl_cache",
    "interval_subtract",
)

DRAFTER = "qwen3:4b-instruct-2507-q4_K_M"
CRITIC = "gemma4:12b"


def ensure_model(client: OllamaClient, tag: str) -> None:
    if tag in set(client.list_models()):
        return
    print(f"[exp14] Pulling {tag} ...", flush=True)
    proc = subprocess.run(["ollama", "pull", tag], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to pull {tag} (rc={proc.returncode})")


if __name__ == "__main__":
    client = OllamaClient()
    ensure_model(client, DRAFTER)
    ensure_model(client, CRITIC)
    selected = [t for t in TASKS if t.task_id in TASKS_6]
    phases = [
        PhaseSpec(
            model=DRAFTER,
            critic_model=CRITIC,
            critic_timeout=300.0,
            strategy="hybrid",
            max_attempts=6,
            label="4b+gemma4-12b-critic | hybrid-6-v2",
            temperature=0.25,
            num_ctx=8192,
            num_predict=3072,
            repeat_penalty=1.03,
            max_phase_seconds=50 * 60.0,
        ),
    ]
    execute_run(
        client=client,
        tasks=selected,
        phases=phases,
        out_dir=ROOT / "runs" / "exp14_4b_gemma4_critic",
        budget_seconds=50 * 60.0,
        request_timeout=600.0,
        cooldown_seconds=2.0,
        save_traces=True,
    )
