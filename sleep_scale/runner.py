from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TextIO

from .models import AttemptRecord, PhaseSpec, Task
from .ollama_client import ChatClient
from .report import generate_all_reports
from .strategies import run_task_phase

DEFAULT_BASELINE_14B = "qwen2.5-coder:14b"
DEFAULT_THINK_8B = "qwen3:8b"
DEFAULT_THINK_4B = "hf.co/bartowski/Qwen_Qwen3-4B-GGUF:Q4_K_M"
DEFAULT_INSTRUCT_4B = "qwen3:4b-instruct-2507-q4_K_M"


def parse_until_seconds(until_spec: str | None, now: datetime | None = None) -> float | None:
    """Return seconds from local `now` until `HH:MM` (0.0 if within 3h past deadline)."""
    if not until_spec:
        return None
    parts = until_spec.strip().split(":")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Invalid --until time (expected HH:MM): {until_spec!r}")
    hh, mm = int(parts[0]), int(parts[1])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"Invalid --until clock value: {until_spec!r}")
    cur = now if now is not None else datetime.now()
    target = cur.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= cur:
        if (cur - target) <= timedelta(hours=3):
            return 0.0
        target += timedelta(days=1)
    return (target - cur).total_seconds()


def parse_duration_seconds(spec: str | None) -> float | None:
    """Parse durations like '90s', '15m', '3h', '3h15m', or plain seconds."""
    if not spec:
        return None
    s = spec.strip().lower()
    if s in ("0", "none", "unlimited"):
        return None
    total = 0.0
    num = ""
    units = {"s": 1.0, "m": 60.0, "h": 3600.0}
    for ch in s:
        if ch.isdigit() or ch == ".":
            num += ch
        elif ch in units:
            if not num:
                raise ValueError(f"Invalid duration: {spec!r}")
            total += float(num) * units[ch]
            num = ""
        else:
            raise ValueError(f"Invalid duration: {spec!r}")
    if num:
        total += float(num)
    if total <= 0:
        raise ValueError(f"Duration must be positive: {spec!r}")
    return total


def build_preset_phases(
    preset: str,
    *,
    model_14b: str = DEFAULT_BASELINE_14B,
    model_8b: str = DEFAULT_THINK_8B,
    model_4b: str = DEFAULT_THINK_4B,
    model_4b_inst: str = DEFAULT_INSTRUCT_4B,
) -> tuple[list[PhaseSpec], tuple[str, ...] | None, float | None]:
    """Return (phases, optional_task_id_subset, default_budget_seconds)."""
    if preset == "quick":
        # Fast 3-task smoke test (~5-12 min on M4 Air 24GB).
        subset = ("slugify_unique", "lru_ttl_cache", "semver_range")
        phases = [
            PhaseSpec(model=model_14b, strategy="oneshot", max_attempts=1, label="14b-coder | 1-shot", temperature=0.1, num_ctx=6144, num_predict=2560),
            PhaseSpec(model=model_4b_inst, strategy="oneshot", max_attempts=1, label="4b-inst | 1-shot", temperature=0.2, num_ctx=8192, num_predict=3584),
            PhaseSpec(model=model_4b_inst, strategy="repair", max_attempts=3, label="4b-inst | repair-3", temperature=0.3, num_ctx=8192, num_predict=3584),
            PhaseSpec(model=model_8b, strategy="oneshot", max_attempts=1, label="8b-fast | 1-shot", temperature=0.2, think=False, num_ctx=8192, num_predict=3072),
        ]
        return phases, subset, 25 * 60.0

    if preset == "medium":
        phases = [
            PhaseSpec(model=model_14b, strategy="oneshot", max_attempts=1, label="14b-coder | 1-shot", temperature=0.1, num_ctx=6144, num_predict=2560, max_phase_seconds=60 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="oneshot", max_attempts=1, label="4b-inst | 1-shot", temperature=0.2, num_ctx=8192, num_predict=3584, max_phase_seconds=25 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="repair", max_attempts=6, label="4b-inst | repair-6", temperature=0.3, num_ctx=8192, num_predict=3584, max_phase_seconds=50 * 60.0),
            PhaseSpec(model=model_8b, strategy="oneshot", max_attempts=1, label="8b-fast | 1-shot", temperature=0.2, think=False, num_ctx=8192, num_predict=3072, max_phase_seconds=25 * 60.0),
            PhaseSpec(model=model_8b, strategy="repair", max_attempts=5, label="8b-fast | repair-5", temperature=0.3, think=False, num_ctx=8192, num_predict=3072, max_phase_seconds=60 * 60.0),
        ]
        return phases, None, 150 * 60.0

    if preset == "budget3h":
        phases = [
            PhaseSpec(model=model_14b, strategy="oneshot", max_attempts=1, label="14b-coder | 1-shot", temperature=0.1, num_ctx=6144, num_predict=2560, max_phase_seconds=60 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="oneshot", max_attempts=1, label="4b-inst | 1-shot", temperature=0.2, num_ctx=8192, num_predict=3584, max_phase_seconds=25 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="repair", max_attempts=8, label="4b-inst | repair-8", temperature=0.3, num_ctx=8192, num_predict=3584, max_phase_seconds=50 * 60.0),
            PhaseSpec(model=model_8b, strategy="oneshot", max_attempts=1, label="8b-fast | 1-shot", temperature=0.2, think=False, num_ctx=8192, num_predict=3072, max_phase_seconds=25 * 60.0),
            PhaseSpec(model=model_8b, strategy="repair", max_attempts=6, label="8b-fast | repair-6", temperature=0.3, think=False, num_ctx=8192, num_predict=3072, max_phase_seconds=55 * 60.0),
        ]
        return phases, None, 195 * 60.0

    if preset == "overnight":
        # Calibrated to measured M4 Air 24GB speeds (~7 tok/s 14B, ~14-21 tok/s 4B, ~8-9 tok/s 8B).
        # Compares 14B 1-shot vs fast (non-thinking) multi-attempt 4B/8B vs built-in <think> mode.
        phases = [
            PhaseSpec(model=model_14b, strategy="oneshot", max_attempts=1, label="14b-coder | 1-shot", temperature=0.1, num_ctx=6144, num_predict=2560, max_phase_seconds=65 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="oneshot", max_attempts=1, label="4b-inst | 1-shot", temperature=0.2, num_ctx=8192, num_predict=3584, max_phase_seconds=25 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="repair", max_attempts=8, label="4b-inst | repair-8", temperature=0.3, num_ctx=8192, num_predict=3584, max_phase_seconds=65 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="best_of_n", max_attempts=8, label="4b-inst | best-of-8", temperature=0.7, num_ctx=8192, num_predict=3584, max_phase_seconds=55 * 60.0),
            PhaseSpec(model=model_4b, strategy="oneshot", max_attempts=1, label="4b-think | 1-shot", temperature=0.2, think=True, num_ctx=10240, num_predict=8192, max_phase_seconds=60 * 60.0, request_timeout=720.0),
            PhaseSpec(model=model_8b, strategy="oneshot", max_attempts=1, label="8b-fast | 1-shot", temperature=0.2, think=False, num_ctx=8192, num_predict=3072, max_phase_seconds=30 * 60.0),
            PhaseSpec(model=model_8b, strategy="repair", max_attempts=6, label="8b-fast | repair-6", temperature=0.3, think=False, num_ctx=8192, num_predict=3072, max_phase_seconds=75 * 60.0),
            PhaseSpec(model=model_8b, strategy="debate", max_attempts=4, label="8b-fast | debate-4", temperature=0.35, think=False, num_ctx=8192, num_predict=3072, max_phase_seconds=60 * 60.0),
            PhaseSpec(model=model_8b, strategy="oneshot", max_attempts=1, label="8b-think | 1-shot", temperature=0.2, think=True, num_ctx=10240, num_predict=8192, max_phase_seconds=60 * 60.0, request_timeout=1080.0),
        ]
        return phases, None, 450 * 60.0

    if preset == "exp2":
        # Exp 2 (20 tasks): removes the 2048 truncation bottleneck (num_predict=4096),
        # uses round-robin scheduling + duplicate-hash loop-breaker (already default),
        # and drops unbounded <think> phases in favor of crisp fast-mode comparisons.
        phases = [
            PhaseSpec(model=model_14b, strategy="oneshot", max_attempts=1, label="14b-coder | 1-shot", temperature=0.1, num_ctx=8192, num_predict=4096, max_phase_seconds=50 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="oneshot", max_attempts=1, label="4b-inst | 1-shot", temperature=0.2, num_ctx=8192, num_predict=4096, max_phase_seconds=35 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="repair", max_attempts=4, label="4b-inst | repair-4", temperature=0.3, num_ctx=8192, num_predict=4096, max_phase_seconds=70 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="best_of_n", max_attempts=4, label="4b-inst | best-of-4", temperature=0.7, num_ctx=8192, num_predict=4096, max_phase_seconds=60 * 60.0),
            PhaseSpec(model=model_8b, strategy="repair", max_attempts=4, label="8b-fast | repair-4", temperature=0.3, think=False, num_ctx=8192, num_predict=4096, max_phase_seconds=70 * 60.0),
        ]
        return phases, None, 285 * 60.0

    if preset == "exp2-short":
        # Focused 12-task slice of Exp 2 (4 easy + 4 easy-tricky + 4 medium) for a ~2h afternoon run.
        subset = (
            "slugify_unique", "roman_codec", "flatten_json", "csv_lite",
            "semver_range", "lru_ttl_cache", "interval_subtract", "rle_escape",
            "expr_eval", "glob_match", "cron_next", "topo_kahn_priority",
        )
        phases = [
            PhaseSpec(model=model_14b, strategy="oneshot", max_attempts=1, label="14b-coder | 1-shot", temperature=0.1, num_ctx=8192, num_predict=4096, max_phase_seconds=28 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="oneshot", max_attempts=1, label="4b-inst | 1-shot", temperature=0.2, num_ctx=8192, num_predict=4096, max_phase_seconds=18 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="repair", max_attempts=4, label="4b-inst | repair-4", temperature=0.3, num_ctx=8192, num_predict=4096, max_phase_seconds=40 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="best_of_n", max_attempts=4, label="4b-inst | best-of-4", temperature=0.7, num_ctx=8192, num_predict=4096, max_phase_seconds=34 * 60.0),
            PhaseSpec(model=model_8b, strategy="repair", max_attempts=4, label="8b-fast | repair-4", temperature=0.3, think=False, num_ctx=8192, num_predict=4096, max_phase_seconds=38 * 60.0),
        ]
        return phases, subset, 160 * 60.0

    if preset == "exp3":
        # Exp 3 (same 12 tasks as exp2-short): tests the smart `hybrid` escalation ladder
        # (fast repair -> skeptical critic -> clean-slate restart with pitfalls + best-draft anchor)
        # with repeat_penalty + num_predict=3072 to eliminate the 4096 runaway loops from Exp 2,
        # compared against both 14b 1-shot AND a fairer 14b repair-2 baseline.
        subset = (
            "slugify_unique", "roman_codec", "flatten_json", "csv_lite",
            "semver_range", "lru_ttl_cache", "interval_subtract", "rle_escape",
            "expr_eval", "glob_match", "cron_next", "topo_kahn_priority",
        )
        phases = [
            PhaseSpec(model=model_14b, strategy="oneshot", max_attempts=1, label="14b-coder | 1-shot", temperature=0.1, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, max_phase_seconds=25 * 60.0),
            PhaseSpec(model=model_14b, strategy="repair", max_attempts=2, label="14b-coder | repair-2", temperature=0.25, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, max_phase_seconds=35 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="oneshot", max_attempts=1, label="4b-inst | 1-shot", temperature=0.2, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, max_phase_seconds=16 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="hybrid", max_attempts=6, label="4b-inst | hybrid-6", temperature=0.25, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, max_phase_seconds=55 * 60.0),
            PhaseSpec(model=model_8b, strategy="hybrid", max_attempts=4, label="8b-fast | hybrid-4", temperature=0.25, think=False, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, max_phase_seconds=50 * 60.0),
        ]
        return phases, subset, 185 * 60.0

    if preset == "exp3-4b":
        # Fast ~1h15m focused Exp 3 slice: can 2.5 GB 4b-inst hybrid-6 clearly beat 9.0 GB 14b 1-shot?
        subset = (
            "slugify_unique", "roman_codec", "flatten_json", "csv_lite",
            "semver_range", "lru_ttl_cache", "interval_subtract", "rle_escape",
            "expr_eval", "glob_match", "cron_next", "topo_kahn_priority",
        )
        phases = [
            PhaseSpec(model=model_14b, strategy="oneshot", max_attempts=1, label="14b-coder | 1-shot", temperature=0.1, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, max_phase_seconds=25 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="oneshot", max_attempts=1, label="4b-inst | 1-shot", temperature=0.2, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, max_phase_seconds=16 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="hybrid", max_attempts=6, label="4b-inst | hybrid-6", temperature=0.25, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, max_phase_seconds=58 * 60.0),
        ]
        return phases, subset, 100 * 60.0

    if preset == "exp6-decompose":
        # Exp 6 (same 6 focused tasks as exp4/exp5): tests plan-then-implement (`decompose`)
        # comparing 4b self-planning vs 8b planning+critique + 4b coding.
        subset = (
            "slugify_unique", "roman_codec", "flatten_json",
            "csv_lite", "lru_ttl_cache", "interval_subtract",
        )
        phases = [
            PhaseSpec(model=model_4b_inst, strategy="decompose", max_attempts=4, label="4b-inst | decompose-4", temperature=0.25, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, max_phase_seconds=25 * 60.0),
            PhaseSpec(model=model_4b_inst, strategy="decompose", max_attempts=4, label="4b+8b-plan | decompose-4", temperature=0.25, num_ctx=8192, num_predict=3072, repeat_penalty=1.03, critic_model=model_8b, max_phase_seconds=30 * 60.0),
        ]
        return phases, subset, 55 * 60.0

    raise ValueError(f"Unknown preset: {preset!r} (choose from: quick, medium, budget3h, overnight, exp2, exp2-short, exp3, exp3-4b, exp6-decompose)")


def load_records(jsonl_path: Path) -> list[AttemptRecord]:
    records: list[AttemptRecord] = []
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(AttemptRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, TypeError, KeyError):
                continue
    return records


def _append_record(fh: TextIO, rec: AttemptRecord) -> None:
    fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


def _fmt_sec(sec: float) -> str:
    sec = max(0.0, sec)
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(int(round(sec)), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def _start_caffeinate() -> subprocess.Popen[bytes] | None:
    if sys.platform != "darwin":
        return None
    binary = shutil.which("caffeinate")
    if not binary:
        return None
    try:
        return subprocess.Popen(
            [binary, "-i", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None


def execute_run(
    *,
    client: ChatClient,
    tasks: list[Task],
    phases: list[PhaseSpec],
    out_dir: Path,
    budget_seconds: float | None = None,
    request_timeout: float = 600.0,
    cooldown_seconds: float = 2.0,
    base_seed: int = 42,
    use_caffeinate: bool = True,
    stop_on_pass: bool = True,
    round_robin: bool = True,
    save_traces: bool = False,
    log_stream: TextIO = sys.stdout,
) -> dict[str, object]:
    """Run all phases with incremental JSONL checkpointing, resume, and reporting."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".lock"
    lock_fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock_fh.seek(0)
        holder = lock_fh.read().strip()
        lock_fh.close()
        raise RuntimeError(
            f"Output directory is already locked by another sleep-scale run ({lock_path}: {holder or 'active'})."
        ) from exc
    lock_fh.seek(0)
    lock_fh.truncate()
    lock_fh.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n")
    lock_fh.flush()

    work_root = out_dir / ".work"
    work_root.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    traces_path = out_dir / "traces.jsonl"
    meta_path = out_dir / "meta.json"

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    existing = load_records(results_path)

    if budget_seconds is not None and budget_seconds <= 0:
        log_stream.write(f"=== sleep-scale run {run_id}: deadline/budget already elapsed (<=0s); exiting cleanly. ===\n")
        log_stream.flush()
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass
        return {
            "run_id": run_id,
            "elapsed_seconds": 0.0,
            "new_attempts": 0,
            "total_records": len(existing),
            "hit_budget": True,
            "phase_statuses": [],
            "out_dir": str(out_dir),
        }

    grouped: dict[tuple[str, str], list[AttemptRecord]] = defaultdict(list)
    for rec in existing:
        grouped[(rec.strategy_label, rec.task_id)].append(rec)

    meta = {
        "last_run_id": run_id,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task_ids": [t.task_id for t in tasks],
        "phases": [
            {
                "label": p.label,
                "model": p.model,
                "strategy": p.strategy,
                "max_attempts": p.max_attempts,
                "temperature": p.temperature,
                "num_ctx": p.num_ctx,
                "num_predict": p.num_predict,
                "think": p.think,
                "repeat_penalty": p.repeat_penalty,
                "critic_model": p.critic_model,
                "max_phase_seconds": p.max_phase_seconds,
            }
            for p in phases
        ],
        "budget_seconds": budget_seconds,
        "request_timeout": request_timeout,
        "cooldown_seconds": cooldown_seconds,
        "round_robin": round_robin,
        "save_traces": save_traces,
        "resumed_records": len(existing),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    started = time.monotonic()
    deadline = started + budget_seconds if budget_seconds is not None else None
    caff = _start_caffeinate() if use_caffeinate else None

    def log(msg: str) -> None:
        log_stream.write(msg + "\n")
        log_stream.flush()

    log(f"=== sleep-scale run {run_id} ===")
    log(f"Output: {out_dir}")
    log(f"Tasks: {len(tasks)} | Phases: {len(phases)} | Resumed records: {len(existing)}")
    if budget_seconds is not None:
        log(f"Budget: {_fmt_sec(budget_seconds)} | Cooldown: {cooldown_seconds:.1f}s | Caffeinate: {'on' if caff else 'off'}")

    all_records = list(existing)
    new_count = 0
    hit_budget = False
    phase_statuses: list[dict[str, object]] = []

    trace_fh: TextIO | None = None
    try:
        if save_traces:
            trace_fh = traces_path.open("a", encoding="utf-8")

        def on_trace(item: dict[str, object]) -> None:
            if trace_fh is None:
                return
            trace_fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            trace_fh.flush()
            os.fsync(trace_fh.fileno())

        trace_cb = on_trace if save_traces else None

        with results_path.open("a", encoding="utf-8") as fh:
            for p_idx, phase in enumerate(phases, start=1):
                if deadline is not None and time.monotonic() >= deadline:
                    hit_budget = True
                    log(f"[phase {p_idx}/{len(phases)}] Skipping {phase.label}: global budget reached.")
                    phase_statuses.append({"label": phase.label, "status": "skipped_budget"})
                    break

                phase_start = time.monotonic()
                phase_deadline = (
                    phase_start + phase.max_phase_seconds if phase.max_phase_seconds is not None else None
                )
                phase_tasks = (
                    [t for t in tasks if t.task_id in phase.task_ids]
                    if phase.task_ids is not None
                    else tasks
                )
                cap_str = f", cap {_fmt_sec(phase.max_phase_seconds)}" if phase.max_phase_seconds else ""
                order_str = ", round-robin" if (round_robin and phase.max_attempts > 1) else ""
                log(f"\n--- Phase {p_idx}/{len(phases)}: {phase.label} ({phase.model}, max {phase.max_attempts}{cap_str}{order_str}) ---")

                phase_stop = "complete"
                cached_logged: set[str] = set()

                def _make_on_rec(t_idx: int, task: Task, key: tuple[str, str]):
                    def on_rec(rec: AttemptRecord) -> None:
                        nonlocal new_count
                        _append_record(fh, rec)
                        all_records.append(rec)
                        grouped[key].append(rec)
                        new_count += 1
                        tag = "PASS" if rec.passed else rec.error_kind.upper()
                        dup_flag = " [DUP]" if rec.duplicate_of_prior else ""
                        crit_flag = " [CRITIC_ERR]" if rec.critic_error else ""
                        temp_flag = f" t={rec.temperature:.2f}" if abs(rec.temperature - phase.temperature) > 1e-6 else ""
                        log(
                            f"  [{t_idx:02d}/{len(phase_tasks):02d}] {task.task_id:<22} "
                            f"try {rec.attempt_index}/{rec.max_attempts} -> {tag:<12} "
                            f"{rec.tests_passed}/{rec.tests_run} tests | "
                            f"{rec.llm_wall_seconds + rec.extra_wall_seconds:5.1f}s | "
                            f"{rec.eval_tokens + rec.extra_eval_tokens:4d} tok ({rec.tokens_per_second:4.1f}/s) | "
                            f"done={rec.done_reason}{temp_flag}{dup_flag}{crit_flag}"
                        )
                    return on_rec

                if round_robin and phase.max_attempts > 1:
                    for round_idx in range(1, phase.max_attempts + 1):
                        any_pending_in_round = False
                        for t_idx, task in enumerate(phase_tasks, start=1):
                            key = (phase.label, task.task_id)
                            prior = grouped[key]
                            if prior and ((stop_on_pass and any(r.passed for r in prior)) or len(prior) >= phase.max_attempts):
                                if task.task_id not in cached_logged and round_idx == 1:
                                    status = "PASS" if any(r.passed for r in prior) else "FAIL"
                                    log(f"  [{t_idx:02d}/{len(phase_tasks):02d}] {task.task_id:<22} (cached {status}, {len(prior)} tries)")
                                    cached_logged.add(task.task_id)
                                continue
                            if len(prior) >= round_idx:
                                continue
                            any_pending_in_round = True
                            new_recs, reason = run_task_phase(
                                run_id=run_id,
                                client=client,
                                phase=phase,
                                task=task,
                                work_root=work_root,
                                existing_records=prior,
                                on_record=_make_on_rec(t_idx, task, key),
                                deadline_monotonic=deadline,
                                phase_deadline_monotonic=phase_deadline,
                                request_timeout=request_timeout,
                                cooldown_seconds=0.0,
                                base_seed=base_seed + t_idx * 10_007,
                                stop_on_pass=stop_on_pass,
                                max_new_attempts=1,
                                on_trace=trace_cb,
                            )
                            if reason == "budget":
                                hit_budget = True
                                phase_stop = "budget"
                                log("  -> Global budget reached; stopping cleanly.")
                                break
                            if reason == "phase_budget":
                                phase_stop = "phase_budget"
                                log(f"  -> Phase cap reached ({_fmt_sec(phase.max_phase_seconds or 0)}); moving to next phase.")
                                break
                            if cooldown_seconds > 0 and new_recs:
                                time.sleep(cooldown_seconds)
                        if phase_stop != "complete":
                            break
                        if not any_pending_in_round:
                            # All remaining tasks are either solved, exhausted, or already past this round.
                            if all(
                                (grouped[(phase.label, t.task_id)] and (
                                    (stop_on_pass and any(r.passed for r in grouped[(phase.label, t.task_id)]))
                                    or len(grouped[(phase.label, t.task_id)]) >= phase.max_attempts
                                ))
                                for t in phase_tasks
                            ):
                                break
                else:
                    for t_idx, task in enumerate(phase_tasks, start=1):
                        key = (phase.label, task.task_id)
                        prior = grouped[key]
                        _, reason = run_task_phase(
                            run_id=run_id,
                            client=client,
                            phase=phase,
                            task=task,
                            work_root=work_root,
                            existing_records=prior,
                            on_record=_make_on_rec(t_idx, task, key),
                            deadline_monotonic=deadline,
                            phase_deadline_monotonic=phase_deadline,
                            request_timeout=request_timeout,
                            cooldown_seconds=cooldown_seconds,
                            base_seed=base_seed + t_idx * 10_007,
                            stop_on_pass=stop_on_pass,
                            on_trace=trace_cb,
                        )
                        task_recs = grouped[key]
                        if reason == "already_done":
                            status = "PASS" if any(r.passed for r in task_recs) else "FAIL"
                            log(f"  [{t_idx:02d}/{len(phase_tasks):02d}] {task.task_id:<22} (cached {status}, {len(task_recs)} tries)")
                        elif reason == "budget":
                            hit_budget = True
                            phase_stop = "budget"
                            log("  -> Global budget reached; stopping cleanly.")
                            break
                        elif reason == "phase_budget":
                            phase_stop = "phase_budget"
                            log(f"  -> Phase cap reached ({_fmt_sec(phase.max_phase_seconds or 0)}); moving to next phase.")
                            break

                attempted_in_phase = sum(1 for t in phase_tasks if grouped[(phase.label, t.task_id)])
                solved_in_phase = sum(
                    1 for t in phase_tasks if any(r.passed for r in grouped[(phase.label, t.task_id)])
                )

                elapsed = time.monotonic() - phase_start
                log(
                    f"Phase summary [{phase.label}]: {solved_in_phase}/{len(phase_tasks)} solved "
                    f"({attempted_in_phase} attempted) in {_fmt_sec(elapsed)} [{phase_stop}]"
                )
                phase_statuses.append({
                    "label": phase.label,
                    "status": phase_stop,
                    "solved": solved_in_phase,
                    "attempted": attempted_in_phase,
                    "total": len(phase_tasks),
                    "elapsed_seconds": round(elapsed, 1),
                })

                # Refresh partial reports after every phase so progress is always viewable.
                if all_records:
                    generate_all_reports(all_records, tasks, out_dir, phases=phases)

                if hit_budget:
                    break
    finally:
        if trace_fh is not None:
            try:
                trace_fh.close()
            except Exception:
                pass
        if caff is not None:
            try:
                caff.terminate()
                caff.wait(timeout=3)
            except Exception:
                pass
        # Clean leftover state files only if every phase completed without a budget cut.
        all_complete = (not hit_budget) and all(ps.get("status") == "complete" for ps in phase_statuses)
        if all_complete:
            shutil.rmtree(work_root, ignore_errors=True)
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            lock_fh.close()
        except OSError:
            pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass

    total_elapsed = time.monotonic() - started
    summary_text = ""
    if all_records:
        artifacts = generate_all_reports(all_records, tasks, out_dir, phases=phases)
        summary_text = str(artifacts.get("terminal_summary", ""))
        log("\n" + summary_text)

    log(f"\nDone in {_fmt_sec(total_elapsed)}. New attempts: {new_count}. Total saved: {len(all_records)}.")
    return {
        "run_id": run_id,
        "elapsed_seconds": round(total_elapsed, 1),
        "new_attempts": new_count,
        "total_records": len(all_records),
        "hit_budget": hit_budget,
        "phase_statuses": phase_statuses,
        "out_dir": str(out_dir),
    }
