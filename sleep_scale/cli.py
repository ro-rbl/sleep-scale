from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .models import PhaseSpec
from .ollama_client import OllamaClient
from .report import generate_all_reports
from .runner import (
    DEFAULT_BASELINE_14B,
    DEFAULT_INSTRUCT_4B,
    DEFAULT_THINK_4B,
    DEFAULT_THINK_8B,
    build_preset_phases,
    execute_run,
    load_records,
    parse_duration_seconds,
    parse_until_seconds,
)
from .verifier import verify_solution


def _load_benchmark_tasks():
    from tasks.benchmark import TASKS

    return list(TASKS)


def cmd_list_tasks(_args: argparse.Namespace) -> int:
    tasks = _load_benchmark_tasks()
    print(f"{'ID':<24} {'Difficulty':<12} {'Category':<16} Title")
    print("-" * 80)
    for t in tasks:
        print(f"{t.task_id:<24} {t.difficulty:<12} {t.category:<16} {t.title}")
    print(f"\nTotal: {len(tasks)} tasks")
    return 0


def cmd_verify_tasks(args: argparse.Namespace) -> int:
    from tasks.reference_solutions import REFERENCE_SOLUTIONS

    tasks = _load_benchmark_tasks()
    work_root = Path(args.work_dir).resolve()
    failures = 0
    for t in tasks:
        ref = REFERENCE_SOLUTIONS.get(t.task_id)
        if not ref:
            print(f"MISSING  {t.task_id}")
            failures += 1
            continue
        ok_res = verify_solution(t, ref, work_root=work_root)
        bad_res = verify_solution(t, "# intentionally empty\n", work_root=work_root)
        if ok_res.passed and not bad_res.passed:
            print(f"OK       {t.task_id:<24} ({ok_res.tests_run} tests, {ok_res.wall_seconds:.2f}s)")
        else:
            failures += 1
            print(f"FAIL     {t.task_id:<24} ref_passed={ok_res.passed} empty_passed={bad_res.passed}")
            if not ok_res.passed:
                print("  " + ok_res.feedback.replace("\n", "\n  "))
    print(f"\nVerified {len(tasks)} tasks; failures={failures}")
    shutil.rmtree(work_root, ignore_errors=True)
    return 1 if failures else 0


def cmd_preflight(args: argparse.Namespace) -> int:
    client = OllamaClient(host=args.host)
    print(f"Checking Ollama at {client.host} ...")
    try:
        models = client.list_models()
    except Exception as exc:
        print(f"RED: Could not reach Ollama: {exc}")
        return 1
    print(f"GREEN: Reachable. Installed models ({len(models)}):")
    for m in models:
        print(f"  - {m}")
    probe_model = args.model or (DEFAULT_THINK_4B if DEFAULT_THINK_4B in models else (models[0] if models else None))
    if probe_model:
        print(f"\nProbing chat endpoint with {probe_model} ...")
        resp = client.chat(
            probe_model,
            [{"role": "user", "content": "Return just `def add(a, b): return a + b` in a python fence."}],
            temperature=0.0,
            num_predict=256,
            timeout_seconds=60.0,
        )
        if resp.error:
            print(f"RED: Chat failed: {resp.error}")
            return 1
        print(
            f"GREEN: done_reason={resp.done_reason} eval={resp.eval_count} tok "
            f"({resp.tokens_per_second:.1f} tok/s) thinking_chars={len(resp.thinking)} "
            f"content_chars={len(resp.content)} wall={resp.wall_seconds:.2f}s"
        )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    all_tasks = _load_benchmark_tasks()
    client = OllamaClient(host=args.host)

    try:
        installed = set(client.list_models())
    except Exception as exc:
        print(f"ERROR: Could not reach Ollama at {client.host}: {exc}", file=sys.stderr)
        return 1

    if args.custom_model:
        phases = [
            PhaseSpec(
                model=args.custom_model,
                strategy=args.strategy,
                max_attempts=args.max_attempts,
                label=args.label or f"{args.custom_model} | {args.strategy}-{args.max_attempts}",
                temperature=args.temperature,
                num_ctx=args.num_ctx,
                num_predict=args.num_predict,
                think=False if args.no_think else (True if args.think else None),
                repeat_penalty=args.repeat_penalty,
                critic_model=args.critic_model,
                critic_timeout=args.critic_timeout,
            )
        ]
        subset = None
        default_budget = None
    else:
        phases, subset, default_budget = build_preset_phases(
            args.preset,
            model_14b=args.model_14b,
            model_8b=args.model_8b,
            model_4b=args.model_4b,
            model_4b_inst=args.model_4b_inst,
        )

    needed = {p.model for p in phases} | {p.critic_model for p in phases if p.critic_model}
    missing = sorted(m for m in needed if m not in installed)
    if missing:
        print(f"ERROR: Missing Ollama model(s): {', '.join(missing)}", file=sys.stderr)
        print("Installed models:", ", ".join(sorted(installed)), file=sys.stderr)
        return 1

    if args.tasks:
        wanted = [x.strip() for x in args.tasks.split(",") if x.strip()]
        task_map = {t.task_id: t for t in all_tasks}
        unknown = [x for x in wanted if x not in task_map]
        if unknown:
            print(f"ERROR: Unknown task id(s): {', '.join(unknown)}", file=sys.stderr)
            return 1
        selected_tasks = [task_map[x] for x in wanted]
    elif subset is not None:
        selected_tasks = [t for t in all_tasks if t.task_id in subset]
    else:
        selected_tasks = all_tasks

    budget = parse_duration_seconds(args.budget) if args.budget is not None else default_budget
    until_sec = parse_until_seconds(args.until) if args.until else None
    if until_sec is not None:
        budget = until_sec if budget is None else min(budget, until_sec)
    out_dir = Path(args.out).resolve()

    try:
        execute_run(
            client=client,
            tasks=selected_tasks,
            phases=phases,
            out_dir=out_dir,
            budget_seconds=budget,
            request_timeout=args.request_timeout,
            cooldown_seconds=args.cooldown,
            base_seed=args.seed,
            use_caffeinate=not args.no_caffeinate,
            round_robin=not args.sequential,
            save_traces=args.save_traces,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    results_path = out_dir / "results.jsonl"
    if not results_path.exists():
        print(f"ERROR: No results.jsonl found in {out_dir}", file=sys.stderr)
        return 1
    records = load_records(results_path)
    all_tasks = _load_benchmark_tasks()
    seen_ids = {r.task_id for r in records}
    tasks = [t for t in all_tasks if t.task_id in seen_ids] or all_tasks
    artifacts = generate_all_reports(records, tasks, out_dir)
    print(artifacts["terminal_summary"])
    print(f"\nWrote:\n  {artifacts['report_md']}\n  {artifacts['report_html']}\n  {artifacts['chart_time_svg']}\n  {artifacts['chart_attempts_svg']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sleep-scale", description="Test-time compute scaling harness for local Ollama models.")
    p.add_argument("--host", default=None, help="Ollama base URL (default: $OLLAMA_HOST or http://127.0.0.1:11434)")
    sub = p.add_subparsers(dest="command", required=True)

    sp_list = sub.add_parser("list-tasks", help="List available benchmark tasks.")
    sp_list.set_defaults(func=cmd_list_tasks)

    sp_ver = sub.add_parser("verify-tasks", help="Verify every benchmark task passes its reference solution and fails empty code.")
    sp_ver.add_argument("--work-dir", default=".work_verify", help="Scratch directory inside project (never /tmp).")
    sp_ver.set_defaults(func=cmd_verify_tasks)

    sp_pre = sub.add_parser("preflight", help="Check Ollama connectivity, models, and chat response shape.")
    sp_pre.add_argument("--model", default=None, help="Model to probe.")
    sp_pre.set_defaults(func=cmd_preflight)

    sp_run = sub.add_parser("run", help="Run (or resume) a scaling benchmark.")
    sp_run.add_argument("--preset", default="quick", choices=["quick", "medium", "budget3h", "overnight", "exp2", "exp2-short", "exp3", "exp3-4b", "exp6-decompose"])
    sp_run.add_argument("--out", default="runs/latest", help="Output directory (re-using resumes automatically).")
    sp_run.add_argument("--budget", default=None, help="Hard wall-clock budget, e.g. '20m', '3h15m', '6h', or 'none'.")
    sp_run.add_argument("--until", default=None, help="Local 24h wall-clock stop time (HH:MM, e.g. '05:50'). Caps --budget.")
    sp_run.add_argument("--tasks", default=None, help="Comma-separated subset of task IDs.")
    sp_run.add_argument("--model-14b", default=DEFAULT_BASELINE_14B)
    sp_run.add_argument("--model-8b", default=DEFAULT_THINK_8B)
    sp_run.add_argument("--model-4b", default=DEFAULT_THINK_4B)
    sp_run.add_argument("--model-4b-inst", default=DEFAULT_INSTRUCT_4B)
    sp_run.add_argument("--custom-model", default=None, help="Run a single custom model/strategy instead of a preset.")
    sp_run.add_argument("--strategy", default="repair", choices=["oneshot", "best_of_n", "repair", "debate", "hybrid", "decompose"])
    sp_run.add_argument("--max-attempts", type=int, default=6)
    sp_run.add_argument("--label", default=None)
    sp_run.add_argument("--temperature", type=float, default=0.3)
    sp_run.add_argument("--repeat-penalty", type=float, default=None, help="Optional Ollama repeat_penalty (e.g. 1.03).")
    sp_run.add_argument("--critic-model", default=None, help="Optional separate critic model for debate/hybrid/decompose (e.g. qwen3:8b).")
    sp_run.add_argument("--critic-timeout", type=float, default=300.0, help="Per-call timeout for critic/planner steps (default: 300s).")
    sp_run.add_argument("--num-ctx", type=int, default=8192)
    sp_run.add_argument("--num-predict", type=int, default=3072)
    sp_run.add_argument("--think", action="store_true", help="Explicitly pass think=true to Ollama.")
    sp_run.add_argument("--no-think", action="store_true", help="Explicitly pass think=false to Ollama.")
    sp_run.add_argument("--request-timeout", type=float, default=600.0)
    sp_run.add_argument("--cooldown", type=float, default=2.0, help="Seconds to pause between attempts (thermal breather).")
    sp_run.add_argument("--seed", type=int, default=42)
    sp_run.add_argument("--no-caffeinate", action="store_true", help="Disable macOS caffeinate during the run.")
    sp_run.add_argument("--sequential", action="store_true", help="Finish all attempts of one task before moving to the next (default: round-robin).")
    sp_run.add_argument("--save-traces", action="store_true", help="Save raw thinking/content/code to traces.jsonl (for think-trim).")
    sp_run.set_defaults(func=cmd_run)

    sp_rep = sub.add_parser("report", help="Regenerate markdown, HTML, and SVG charts from an existing results.jsonl.")
    sp_rep.add_argument("--out", default="runs/latest")
    sp_rep.set_defaults(func=cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
