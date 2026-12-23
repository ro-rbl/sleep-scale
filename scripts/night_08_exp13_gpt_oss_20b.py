#!/usr/bin/env python3
"""shed job: Exp 13 — Pull gpt-oss:20b and benchmark vs Exp 7 6-task champion (~65-85m)."""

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

MODEL = "gpt-oss:20b"


def ensure_model(client: OllamaClient) -> str:
    installed = set(client.list_models())
    if MODEL in installed:
        print(f"[exp13] Using already-installed model: {MODEL}", flush=True)
        return MODEL
    print(f"[exp13] Pulling {MODEL} via ollama pull ...", flush=True)
    proc = subprocess.run(["ollama", "pull", MODEL], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ollama pull {MODEL} failed with rc={proc.returncode}")
    print(f"[exp13] Successfully pulled {MODEL}", flush=True)
    return MODEL


if __name__ == "__main__":
    client = OllamaClient()
    model = ensure_model(client)
    selected = [t for t in TASKS if t.task_id in TASKS_6]
    phases = [
        PhaseSpec(
            model=model,
            strategy="oneshot",
            max_attempts=1,
            label=f"{model} | 1-shot",
            temperature=0.2,
            num_ctx=8192,
            num_predict=4096,
            repeat_penalty=1.03,
            max_phase_seconds=25 * 60.0,
        ),
        PhaseSpec(
            model=model,
            strategy="hybrid",
            max_attempts=6,
            label=f"{model} | hybrid-6",
            temperature=0.25,
            num_ctx=8192,
            num_predict=4096,
            repeat_penalty=1.03,
            critic_timeout=300.0,
            max_phase_seconds=55 * 60.0,
        ),
    ]
    execute_run(
        client=client,
        tasks=selected,
        phases=phases,
        out_dir=ROOT / "runs" / "exp13_gpt_oss_20b",
        budget_seconds=85 * 60.0,
        request_timeout=600.0,
        cooldown_seconds=2.0,
        save_traces=True,
    )
