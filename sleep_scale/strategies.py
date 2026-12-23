from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .code_extract import extract_python_code
from .models import AttemptRecord, ChatResponse, PhaseSpec, Task
from .ollama_client import ChatClient
from .verifier import verify_solution

SYSTEM_PROMPT = (
    "You are an expert Python programmer. "
    "Write clean, concise, correct, self-contained Python 3 code using ONLY the standard library. "
    "Follow the exact function/class names, parameter signatures, and return types requested. "
    "Do NOT include prose explanations, walkthroughs, docstrings, or example usage — "
    "output ONLY a single ```python ... ``` code block."
)

CRITIC_SYSTEM_PROMPT = (
    "You are a ruthless code reviewer looking for subtle bugs, off-by-one errors, "
    "missing edge cases, wrong complexity, or spec mismatches in Python code. "
    "Be concise: list up to 4 concrete defects and how to fix each. If the code looks solid, say 'No obvious defects.'"
)

PLANNER_SYSTEM_PROMPT = (
    "You are a senior Python architect planning a clean implementation BEFORE writing code. "
    "Do NOT write code. Output ONLY two brief bulleted sections (max 12 lines total):\n"
    "1. Helpers: 2-4 small, focused helper functions/classes to decompose the logic.\n"
    "2. Edge cases: the 4-6 trickiest invariants, error conditions, or boundary traps in the spec."
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hash_code(code: str) -> str:
    if not code or not code.strip():
        return ""
    norm = "\n".join(line.rstrip() for line in code.strip().splitlines())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _think_suffix(think: bool | None) -> str:
    if think is True:
        return "\n\nKeep your internal reasoning concise and be sure to finish with the complete ```python``` code block."
    return ""


def _build_plan_messages(task: Task) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task spec:\n{task.prompt.strip()}\n\n"
                "List the helper breakdown and the nastiest edge cases to handle."
            ),
        },
    ]


def _build_planned_initial_messages(
    task: Task,
    plan_text: str,
    *,
    think: bool | None = None,
) -> list[dict[str, str]]:
    user_msg = (
        f"Task:\n{task.prompt.strip()}\n\n"
        f"Architecture & edge-case checklist (follow every item):\n{plan_text.strip()[:1000]}\n\n"
        "Implement the complete, modular Python 3 solution in a single ```python ... ``` block."
        f"{_think_suffix(think)}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def _build_initial_messages(
    task: Task,
    *,
    think: bool | None = None,
    fresh_restart: bool = False,
    history_notes: list[str] | None = None,
    pitfalls: str = "",
) -> list[dict[str, str]]:
    extra = ""
    if fresh_restart:
        summary = ""
        if history_notes:
            summary = " Previous failure kinds: " + "; ".join(history_notes[-4:]) + "."
        pit_block = f"\nKey pitfalls found by reviewer:\n{pitfalls.strip()[:700]}" if pitfalls.strip() else ""
        extra = (
            "\n\nEarlier attempts got stuck or failed."
            f"{summary}{pit_block}\n"
            "Start completely fresh from scratch with a simpler, cleaner design and avoid those pitfalls."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt.strip() + extra + _think_suffix(think)},
    ]


def _build_repair_messages(
    task: Task,
    prev_code: str,
    prev_feedback: str,
    attempt_index: int,
    history_notes: list[str],
    prev_done_reason: str,
    *,
    duplicate_warning: bool = False,
    think: bool | None = None,
) -> list[dict[str, str]]:
    trunc_note = (
        "\nNOTE: Your previous response was truncated by the token limit before finishing. "
        "Write more compact code with no comments or prose and finish the complete ```python``` block."
        if prev_done_reason == "length"
        else ""
    )
    dup_note = (
        "\nWARNING: Your previous attempt produced the EXACT SAME code as an earlier failed attempt! "
        "Do NOT repeat it — change your logic/approach substantially to fix the failing tests."
        if duplicate_warning
        else ""
    )
    history_block = ""
    if len(history_notes) > 1:
        history_block = "\nEarlier attempts summary:\n" + "\n".join(f"- {n}" for n in history_notes[:-1]) + "\n"

    user_msg = (
        f"Task:\n{task.prompt.strip()}\n\n"
        f"{history_block}"
        f"Your previous attempt (#{attempt_index - 1}) failed verification.\n"
        f"Previous code:\n```python\n{prev_code or '# (no code extracted)'}\n```\n\n"
        f"Verifier output:\n```\n{prev_feedback or '(no output)'}\n```"
        f"{trunc_note}{dup_note}{_think_suffix(think)}\n\n"
        "Diagnose the exact root cause and return ONLY the complete, corrected solution in a single ```python ... ``` block."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def _build_critic_messages(task: Task, code: str, feedback: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Spec:\n{task.prompt.strip()}\n\n"
                f"Candidate code:\n```python\n{code or '# (empty)'}\n```\n\n"
                f"Test failure output:\n```\n{feedback or '(none)'}\n```\n\n"
                "List the concrete bugs/edge cases causing failure and the exact fix."
            ),
        },
    ]


def _build_debate_refine_messages(
    task: Task,
    prev_code: str,
    prev_feedback: str,
    critique: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task:\n{task.prompt.strip()}\n\n"
                f"Previous candidate:\n```python\n{prev_code or '# (empty)'}\n```\n\n"
                f"Test failure output:\n```\n{prev_feedback or '(none)'}\n```\n\n"
                f"Reviewer critique:\n{critique.strip() or '(none)'}\n\n"
                "Apply the valid fixes carefully and return the complete corrected solution in a single ```python ... ``` block."
            ),
        },
    ]


def _record_from_response(
    *,
    run_id: str,
    phase: PhaseSpec,
    task: Task,
    attempt_index: int,
    seed: int | None,
    resp: ChatResponse,
    code: str,
    passed: bool,
    error_kind: str,
    tests_run: int,
    tests_passed: int,
    tests_failed: int,
    tests_errored: int,
    timed_out: bool,
    verify_wall: float,
    cumulative_seconds: float,
    feedback: str,
    extra_calls: int = 0,
    extra_eval_tokens: int = 0,
    extra_wall: float = 0.0,
    temperature_used: float | None = None,
    code_hash: str = "",
    duplicate_of_prior: bool = False,
    critic_error: str | None = None,
) -> AttemptRecord:
    non_empty = [line.strip() for line in feedback.splitlines() if line.strip()]
    if len(non_empty) <= 4:
        snippet = " | ".join(non_empty)[:320]
    else:
        snippet = " | ".join([non_empty[0], "...", *non_empty[-3:]])[:320]
    return AttemptRecord(
        run_id=run_id,
        timestamp_utc=_utc_now(),
        model=phase.model,
        strategy=phase.strategy,
        strategy_label=phase.label,
        task_id=task.task_id,
        difficulty=task.difficulty,
        attempt_index=attempt_index,
        max_attempts=phase.max_attempts,
        think_enabled=phase.think,
        temperature=round(temperature_used if temperature_used is not None else phase.temperature, 3),
        seed=seed,
        passed=passed,
        error_kind=error_kind,
        tests_run=tests_run,
        tests_passed=tests_passed,
        tests_failed=tests_failed,
        tests_errored=tests_errored,
        timed_out=timed_out,
        done_reason=resp.done_reason,
        prompt_tokens=resp.prompt_eval_count,
        eval_tokens=resp.eval_count,
        thinking_chars=len(resp.thinking),
        content_chars=len(resp.content),
        code_chars=len(code),
        llm_wall_seconds=round(resp.wall_seconds, 3),
        eval_duration_seconds=round(resp.eval_duration_ns / 1_000_000_000, 3),
        load_duration_seconds=round(resp.load_duration_ns / 1_000_000_000, 3),
        verify_wall_seconds=round(verify_wall, 3),
        cumulative_task_seconds=round(cumulative_seconds, 3),
        tokens_per_second=round(resp.tokens_per_second, 2),
        extra_calls=extra_calls,
        extra_eval_tokens=extra_eval_tokens,
        extra_wall_seconds=round(extra_wall, 3),
        feedback_snippet=snippet,
        client_error=resp.error,
        critic_error=critic_error,
        code_hash=code_hash,
        duplicate_of_prior=duplicate_of_prior,
    )


def run_task_phase(
    *,
    run_id: str,
    client: ChatClient,
    phase: PhaseSpec,
    task: Task,
    work_root: Path,
    existing_records: list[AttemptRecord],
    on_record: Callable[[AttemptRecord], None],
    deadline_monotonic: float | None,
    phase_deadline_monotonic: float | None,
    request_timeout: float,
    cooldown_seconds: float,
    base_seed: int,
    stop_on_pass: bool = True,
    max_new_attempts: int | None = None,
    on_trace: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[AttemptRecord], str]:
    """Execute one (phase, task) pair, resuming from existing_records.

    If `max_new_attempts` is set (e.g. 1 for round-robin interleaving), stops after
    running that many new attempts and returns 'step_done' if more remain.
    Returns (new_records, stop_reason) where stop_reason is one of:
    'passed', 'exhausted', 'already_done', 'step_done', 'budget', 'phase_budget'.
    """
    existing = sorted(existing_records, key=lambda r: r.attempt_index)
    if existing:
        if stop_on_pass and any(r.passed for r in existing):
            return [], "already_done"
        if existing[-1].attempt_index >= phase.max_attempts:
            return [], "already_done"

    start_idx = existing[-1].attempt_index + 1 if existing else 1
    end_idx = phase.max_attempts
    if max_new_attempts is not None:
        end_idx = min(end_idx, start_idx + max_new_attempts - 1)
    cumulative = existing[-1].cumulative_task_seconds if existing else 0.0

    # Sidecar files keep the last failed code, best-so-far code, and critique across round-robin steps/restarts.
    safe_lbl = phase.label.replace("/", "_").replace(":", "_").replace("|", "_").replace(" ", "_")
    state_file = work_root / f"state_{safe_lbl}_{task.task_id}.py"
    fb_file = work_root / f"feedback_{safe_lbl}_{task.task_id}.txt"
    best_file = work_root / f"best_{safe_lbl}_{task.task_id}.py"
    best_fb_file = work_root / f"best_fb_{safe_lbl}_{task.task_id}.txt"
    best_meta_file = work_root / f"best_meta_{safe_lbl}_{task.task_id}.json"
    critique_file = work_root / f"critique_{safe_lbl}_{task.task_id}.txt"
    plan_file = work_root / f"plan_{safe_lbl}_{task.task_id}.txt"

    prev_code = state_file.read_text(encoding="utf-8") if state_file.exists() else ""
    if fb_file.exists():
        prev_feedback = fb_file.read_text(encoding="utf-8")
    else:
        prev_feedback = existing[-1].feedback_snippet if existing else ""
    prev_done_reason = existing[-1].done_reason if existing else ""
    best_code = best_file.read_text(encoding="utf-8") if best_file.exists() else prev_code
    best_feedback = best_fb_file.read_text(encoding="utf-8") if best_fb_file.exists() else prev_feedback
    best_score = -1.0
    if best_meta_file.exists():
        try:
            best_score = float(json.loads(best_meta_file.read_text(encoding="utf-8")).get("score", -1.0))
        except Exception:
            best_score = -1.0
    last_critique = critique_file.read_text(encoding="utf-8") if critique_file.exists() else ""
    plan_text = plan_file.read_text(encoding="utf-8") if plan_file.exists() else ""
    history_notes = [
        f"#{r.attempt_index}: {r.error_kind} ({r.tests_passed}/{r.tests_run} passed)"
        + (" [dup]" if r.duplicate_of_prior else "")
        for r in existing
    ]
    seen_hashes = {r.code_hash for r in existing if r.code_hash}
    dup_streak = 0
    for r in reversed(existing):
        if r.duplicate_of_prior:
            dup_streak += 1
        else:
            break

    eff_req_timeout = phase.request_timeout if phase.request_timeout is not None else request_timeout
    new_records: list[AttemptRecord] = []

    for attempt_idx in range(start_idx, end_idx + 1):
        now = time.monotonic()
        if deadline_monotonic is not None and now >= deadline_monotonic:
            return new_records, "budget"
        if phase_deadline_monotonic is not None and now >= phase_deadline_monotonic:
            return new_records, "phase_budget"

        extra_calls = 0
        extra_eval_tokens = 0
        extra_wall = 0.0
        critic_error: str | None = None

        def _aux_timeout() -> float:
            t_lim = min(eff_req_timeout, phase.critic_timeout)
            if deadline_monotonic is not None:
                rem = max(10.0, deadline_monotonic - time.monotonic())
                t_lim = min(t_lim, rem)
            return t_lim

        # Bump temperature & switch to a fresh restart if repair/debate repeats the exact same code.
        eff_temp = phase.temperature
        force_restart = False
        dup_warn = False
        if phase.strategy in ("repair", "debate") and dup_streak > 0:
            eff_temp = min(0.95, phase.temperature + 0.25 * dup_streak)
            if dup_streak >= 2:
                force_restart = True
            else:
                dup_warn = True

        # Choose messages based on strategy.
        if phase.strategy == "decompose" and attempt_idx == 1:
            planner_msgs = _build_plan_messages(task)
            planner_mdl = phase.critic_model or phase.model
            plan_resp = client.chat(
                planner_mdl,
                planner_msgs,
                temperature=0.2,
                seed=base_seed + 503,
                num_ctx=phase.num_ctx,
                num_predict=min(phase.num_predict, 512),
                think=False if (phase.critic_model and phase.think is None) else phase.think,
                repeat_penalty=phase.repeat_penalty,
                timeout_seconds=_aux_timeout(),
            )
            extra_calls = 1
            extra_eval_tokens = plan_resp.eval_count
            extra_wall = plan_resp.wall_seconds
            raw_plan = (plan_resp.content or plan_resp.thinking or "").strip()
            if plan_resp.error or not raw_plan:
                critic_error = plan_resp.error or "planner returned empty response"
                messages = _build_initial_messages(task, think=phase.think)
            else:
                plan_text = raw_plan
                work_root.mkdir(parents=True, exist_ok=True)
                plan_file.write_text(plan_text, encoding="utf-8")
                messages = _build_planned_initial_messages(task, plan_text, think=phase.think)
        elif phase.strategy in ("oneshot", "best_of_n") or attempt_idx == 1 or force_restart:
            messages = _build_initial_messages(
                task,
                think=phase.think,
                fresh_restart=force_restart,
                history_notes=history_notes,
            )
        elif phase.strategy == "repair":
            messages = _build_repair_messages(
                task,
                prev_code,
                prev_feedback,
                attempt_idx,
                history_notes,
                prev_done_reason,
                duplicate_warning=dup_warn,
                think=phase.think,
            )
        elif phase.strategy == "debate":
            critic_msgs = _build_critic_messages(task, prev_code, prev_feedback)
            critic_mdl = phase.critic_model or phase.model
            critic_resp = client.chat(
                critic_mdl,
                critic_msgs,
                temperature=0.2,
                seed=base_seed + attempt_idx * 1009 + 1,
                num_ctx=phase.num_ctx,
                num_predict=min(phase.num_predict, 768),
                think=False if (phase.critic_model and phase.think is None) else phase.think,
                repeat_penalty=phase.repeat_penalty,
                timeout_seconds=_aux_timeout(),
            )
            extra_calls = 1
            extra_eval_tokens = critic_resp.eval_count
            extra_wall = critic_resp.wall_seconds
            raw_critique = (critic_resp.content or critic_resp.thinking or "").strip()
            if critic_resp.error or not raw_critique:
                critic_error = critic_resp.error or "critic returned empty response"
                messages = _build_repair_messages(
                    task,
                    prev_code,
                    prev_feedback,
                    attempt_idx,
                    history_notes,
                    prev_done_reason,
                    duplicate_warning=dup_warn,
                    think=phase.think,
                )
            else:
                messages = _build_debate_refine_messages(task, prev_code, prev_feedback, raw_critique)
        elif phase.strategy in ("hybrid", "decompose"):
            # Escalation ladder anchored on best_code so far (refined after Exp 3):
            #   try 2: fast direct repair (or fresh restart if prior had no code/truncated)
            #   try 3+ (or on dup_streak == 1): skeptical critic + best-draft refine
            #   clean-slate restart ONLY when stuck in a duplicate loop (dup_streak >= 2)
            #   or when no usable draft exists — never discard working partial code blindly!
            anchor_code = best_code or prev_code
            anchor_fb = best_feedback or prev_feedback
            no_usable_draft = (not anchor_code.strip()) or prev_done_reason == "length"
            if dup_streak >= 2 or (attempt_idx == 2 and no_usable_draft):
                eff_temp = min(0.85, max(0.7, phase.temperature + 0.45))
                combined_pitfalls = "\n".join(p for p in (plan_text, last_critique) if p.strip())
                messages = _build_initial_messages(
                    task,
                    think=phase.think,
                    fresh_restart=True,
                    history_notes=history_notes,
                    pitfalls=combined_pitfalls,
                )
            elif dup_streak == 1 or attempt_idx >= 3:
                eff_temp = min(0.8, max(0.55, phase.temperature + 0.30))
                critic_msgs = _build_critic_messages(task, anchor_code, anchor_fb)
                critic_mdl = phase.critic_model or phase.model
                critic_resp = client.chat(
                    critic_mdl,
                    critic_msgs,
                    temperature=0.2,
                    seed=base_seed + attempt_idx * 1009 + 1,
                    num_ctx=phase.num_ctx,
                    num_predict=min(phase.num_predict, 512),
                    think=False if (phase.critic_model and phase.think is None) else phase.think,
                    repeat_penalty=phase.repeat_penalty,
                    timeout_seconds=_aux_timeout(),
                )
                extra_calls = 1
                extra_eval_tokens = critic_resp.eval_count
                extra_wall = critic_resp.wall_seconds
                raw_critique = (critic_resp.content or critic_resp.thinking or "").strip()
                if critic_resp.error or not raw_critique:
                    critic_error = critic_resp.error or "critic returned empty response"
                    messages = _build_repair_messages(
                        task,
                        anchor_code,
                        anchor_fb,
                        attempt_idx,
                        history_notes,
                        prev_done_reason,
                        duplicate_warning=(dup_streak > 0),
                        think=phase.think,
                    )
                else:
                    last_critique = raw_critique
                    work_root.mkdir(parents=True, exist_ok=True)
                    critique_file.write_text(last_critique, encoding="utf-8")
                    messages = _build_debate_refine_messages(task, anchor_code, anchor_fb, last_critique)
            else:
                eff_temp = min(0.6, phase.temperature + 0.15)
                messages = _build_repair_messages(
                    task,
                    anchor_code,
                    anchor_fb,
                    attempt_idx,
                    history_notes,
                    prev_done_reason,
                    duplicate_warning=(dup_streak > 0),
                    think=phase.think,
                )
        else:
            raise ValueError(f"Unknown strategy: {phase.strategy}")

        # Respect remaining wall-clock budget for this single call.
        call_timeout = eff_req_timeout
        if deadline_monotonic is not None:
            remaining = max(10.0, deadline_monotonic - time.monotonic())
            call_timeout = min(call_timeout, remaining)

        seed = base_seed + attempt_idx * 97 + dup_streak * 7919
        resp = client.chat(
            phase.model,
            messages,
            temperature=eff_temp,
            seed=seed,
            num_ctx=phase.num_ctx,
            num_predict=phase.num_predict,
            think=phase.think,
            repeat_penalty=phase.repeat_penalty,
            timeout_seconds=call_timeout,
        )

        if resp.error:
            code = ""
            code_hash = ""
            is_dup = False
            dup_streak = 0
            cumulative += extra_wall + resp.wall_seconds
            rec = _record_from_response(
                run_id=run_id,
                phase=phase,
                task=task,
                attempt_index=attempt_idx,
                seed=seed,
                resp=resp,
                code="",
                passed=False,
                error_kind="client_error",
                tests_run=0,
                tests_passed=0,
                tests_failed=0,
                tests_errored=0,
                timed_out=False,
                verify_wall=0.0,
                cumulative_seconds=cumulative,
                feedback=resp.error,
                extra_calls=extra_calls,
                extra_eval_tokens=extra_eval_tokens,
                extra_wall=extra_wall,
                temperature_used=eff_temp,
                critic_error=critic_error,
            )
            on_record(rec)
            new_records.append(rec)
            history_notes.append(f"#{attempt_idx}: client_error")
            prev_feedback = resp.error
            prev_done_reason = resp.done_reason
        else:
            code = extract_python_code(resp.content)
            code_hash = _hash_code(code)
            is_dup = bool(code_hash and code_hash in seen_hashes)
            if code_hash:
                seen_hashes.add(code_hash)
            dup_streak = (dup_streak + 1) if is_dup else 0
            ver = verify_solution(task, code, work_root=work_root)
            cumulative += extra_wall + resp.wall_seconds + ver.wall_seconds
            rec = _record_from_response(
                run_id=run_id,
                phase=phase,
                task=task,
                attempt_index=attempt_idx,
                seed=seed,
                resp=resp,
                code=code,
                passed=ver.passed,
                error_kind="truncated_no_code" if (ver.error_kind == "no_code" and resp.done_reason == "length") else ver.error_kind,
                tests_run=ver.tests_run,
                tests_passed=ver.tests_passed,
                tests_failed=ver.tests_failed,
                tests_errored=ver.tests_errored,
                timed_out=ver.timed_out,
                verify_wall=ver.wall_seconds,
                cumulative_seconds=cumulative,
                feedback=ver.feedback,
                extra_calls=extra_calls,
                extra_eval_tokens=extra_eval_tokens,
                extra_wall=extra_wall,
                temperature_used=eff_temp,
                code_hash=code_hash,
                duplicate_of_prior=is_dup,
                critic_error=critic_error,
            )
            on_record(rec)
            new_records.append(rec)
            if on_trace is not None:
                on_trace({
                    "run_id": run_id,
                    "timestamp_utc": rec.timestamp_utc,
                    "model": phase.model,
                    "critic_model": phase.critic_model,
                    "critic_error": critic_error,
                    "strategy_label": phase.label,
                    "task_id": task.task_id,
                    "attempt_index": attempt_idx,
                    "passed": ver.passed,
                    "error_kind": rec.error_kind,
                    "done_reason": resp.done_reason,
                    "eval_count": resp.eval_count,
                    "eval_tokens": resp.eval_count,
                    "temperature": eff_temp,
                    "duplicate_of_prior": is_dup,
                    "thinking": resp.thinking,
                    "content": resp.content,
                    "code": code,
                })
            history_notes.append(
                f"#{attempt_idx}: {rec.error_kind} ({ver.tests_passed}/{ver.tests_run} passed)"
                + (" [dup]" if is_dup else "")
            )
            prev_code = code
            prev_feedback = ver.feedback
            prev_done_reason = resp.done_reason
            if not ver.passed:
                work_root.mkdir(parents=True, exist_ok=True)
                if code:
                    state_file.write_text(code, encoding="utf-8")
                fb_file.write_text(ver.feedback or "", encoding="utf-8")
                cur_score = (ver.tests_passed / ver.tests_run) if ver.tests_run > 0 else (-0.1 if code else -0.5)
                if code and cur_score >= best_score:
                    best_score = cur_score
                    best_code = code
                    best_feedback = ver.feedback or ""
                    best_file.write_text(best_code, encoding="utf-8")
                    best_fb_file.write_text(best_feedback, encoding="utf-8")
                    best_meta_file.write_text(json.dumps({"score": best_score}), encoding="utf-8")
            else:
                for p in (state_file, fb_file, best_file, best_fb_file, best_meta_file, critique_file, plan_file):
                    if p.exists():
                        try:
                            os.remove(p)
                        except OSError:
                            pass

            if ver.passed and stop_on_pass:
                return new_records, "passed"

        if cooldown_seconds > 0 and attempt_idx < end_idx:
            time.sleep(cooldown_seconds)

    if end_idx < phase.max_attempts:
        return new_records, "step_done"
    return new_records, "exhausted"
