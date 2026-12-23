#!/usr/bin/env python3
"""shed job: Exp 12 — Pull gemma4:12b (fallback gemma4:e4b) and benchmark vs Exp 7 6-task champion (~50-70m)."""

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

CANDIDATE_MODELS = ("gemma4:12b", "gemma4:e4b")


def ensure_model(client: OllamaClient) -> str:
    installed = set(client.list_models())
    for tag in CANDIDATE_MODELS:
        if tag in installed:
            print(f"[exp12] Using already-installed model: {tag}", flush=True)
            return tag
    for tag in CANDIDATE_MODELS:
        print(f"[exp12] Pulling {tag} via ollama pull ...", flush=True)
        proc = subprocess.run(["ollama", "pull", tag], check=False)
        if proc.returncode == 0:
            print(f"[exp12] Successfully pulled {tag}", flush=True)
            return tag
        print(f"[exp12] Pull failed for {tag} (rc={proc.returncode}), trying next fallback...", flush=True)
    raise RuntimeError(f"Could not pull any candidate model from {CANDIDATE_MODELS}")


if __name__ == "__main__":
    client = OllamaClient()
    model = ensure_model(client)
    short = model.replace(":", "-")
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
            max_phase_seconds=20 * 60.0,
        ),
        PhaseSpec(
            model=model,
            strategy="hybrid",
            max_attempts=6,
            label=f"{model} | hybrid-6",
            temperature=0.25,
            num_ctx=8192,
            num_predict=3072,
            think=False,
            repeat_penalty=1.03,
            critic_timeout=300.0,
            max_phase_seconds=45 * 60.0,
        ),
    ]
    execute_run(
        client=client,
        tasks=selected,
        phases=phases,
        out_dir=ROOT / "runs" / f"exp12_{short}",
        budget_seconds=70 * 60.0,
        request_timeout=600.0,
        cooldown_seconds=2.0,
        save_traces=True,
    )
