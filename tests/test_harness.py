from __future__ import annotations

import shutil
import unittest
from pathlib import Path

from sleep_scale.code_extract import extract_python_code, split_inline_thinking
from sleep_scale.models import ChatResponse, PhaseSpec, Task
from sleep_scale.report import generate_all_reports
from sleep_scale.runner import execute_run, load_records, parse_duration_seconds, parse_until_seconds
from sleep_scale.verifier import verify_solution
from tasks.benchmark import TASKS
from tasks.reference_solutions import REFERENCE_SOLUTIONS

SCRATCH = Path(__file__).resolve().parent.parent / ".work_tests"


class FakeClient:
    """Deterministic in-memory stand-in for OllamaClient."""

    def __init__(self, script: dict[str, list[ChatResponse]], models: list[str] | None = None):
        self.script = script
        self.models = models or ["m-small", "m-big"]
        self.calls: list[dict] = []
        self._cursors: dict[str, int] = {}

    def list_models(self) -> list[str]:
        return list(self.models)

    def chat(self, model, messages, **kwargs) -> ChatResponse:
        self.calls.append({"model": model, "messages": messages, "kwargs": kwargs})
        seq = self.script.get(model, [])
        idx = self._cursors.get(model, 0)
        self._cursors[model] = idx + 1
        if idx < len(seq):
            return seq[idx]
        return ChatResponse(
            content="",
            thinking="out of scripted responses",
            done_reason="stop",
            prompt_eval_count=10,
            eval_count=5,
            eval_duration_ns=100_000_000,
            load_duration_ns=0,
            total_duration_ns=100_000_000,
            wall_seconds=0.1,
        )


def _ok_resp(code: str, eval_tokens: int = 50, wall: float = 0.5, done_reason: str = "stop") -> ChatResponse:
    return ChatResponse(
        content=f"```python\n{code}\n```",
        thinking="some thought",
        done_reason=done_reason,
        prompt_eval_count=20,
        eval_count=eval_tokens,
        eval_duration_ns=int(wall * 1_000_000_000),
        load_duration_ns=0,
        total_duration_ns=int(wall * 1_000_000_000),
        wall_seconds=wall,
    )


class TestCodeExtract(unittest.TestCase):
    def test_fenced_and_inline_think(self):
        raw = "<think>drafting\n```python\nbad()\n```\n</think>\nHere:\n```python\ndef f(x):\n    return x + 1\n```"
        cleaned, think = split_inline_thinking(raw)
        self.assertIn("drafting", think)
        self.assertNotIn("<think>", cleaned)
        self.assertEqual(extract_python_code(raw), "def f(x):\n    return x + 1")

    def test_unclosed_think_and_raw_fallback(self):
        self.assertEqual(extract_python_code("<think>still thinking forever"), "")
        self.assertEqual(extract_python_code("Sure:\ndef g():\n    return 2\n"), "def g():\n    return 2")

    def test_longest_python_block_preferred(self):
        raw = "```python\nx = 1\n```\n```python\ndef real():\n    return 42\n```"
        self.assertEqual(extract_python_code(raw), "def real():\n    return 42")

    def test_tps_wall_fallback(self):
        r = ChatResponse("ok", "", "stop", 10, 100, 0, 0, 0, 5.0)
        self.assertAlmostEqual(r.tokens_per_second, 20.0)


class TestDurationParser(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_duration_seconds("30s"), 30.0)
        self.assertEqual(parse_duration_seconds("5m"), 300.0)
        self.assertEqual(parse_duration_seconds("3h15m"), 11700.0)
        self.assertEqual(parse_duration_seconds("120"), 120.0)
        self.assertIsNone(parse_duration_seconds("none"))
        self.assertIsNone(parse_duration_seconds("0"))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            parse_duration_seconds("abc")
        with self.assertRaises(ValueError):
            parse_duration_seconds("h")


class TestVerifier(unittest.TestCase):
    def setUp(self):
        self.work = SCRATCH / "verifier"
        shutil.rmtree(self.work, ignore_errors=True)
        self.task = Task(
            task_id="tiny_add",
            title="Add",
            difficulty="easy-tricky",
            category="test",
            prompt="Write add(a, b).",
            tests=(
                "import unittest\nfrom solution import add\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self):\n        self.assertEqual(add(2, 3), 5)\n"
            ),
            timeout_seconds=1.0,
        )

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def test_pass_fail_syntax_timeout_nocode(self):
        self.assertTrue(verify_solution(self.task, "def add(a, b):\n    print('noise')\n    return a + b\n", self.work).passed)
        bad = verify_solution(self.task, "def add(a, b):\n    return a - b\n", self.work)
        self.assertFalse(bad.passed)
        self.assertEqual(bad.error_kind, "assertion")
        self.assertEqual(bad.tests_run, 1)
        self.assertEqual(bad.tests_failed, 1)

        syn = verify_solution(self.task, "def add(a, b)\n    return a\n", self.work)
        self.assertEqual(syn.error_kind, "syntax")

        to = verify_solution(self.task, "import time\ndef add(a, b):\n    time.sleep(5)\n", self.work, timeout_seconds=0.3)
        self.assertTrue(to.timed_out)
        self.assertEqual(to.error_kind, "timeout")

        nc = verify_solution(self.task, "", self.work)
        self.assertEqual(nc.error_kind, "no_code")

        imp = verify_solution(self.task, "def wrong_name(a, b):\n    return a + b\n", self.work)
        self.assertEqual(imp.error_kind, "import_error")


class TestRunnerAndResume(unittest.TestCase):
    def setUp(self):
        self.out = SCRATCH / "run_resume"
        shutil.rmtree(self.out, ignore_errors=True)
        self.task = Task(
            task_id="tiny_mul",
            title="Mul",
            difficulty="easy-tricky",
            category="test",
            prompt="Write mul(a, b).",
            tests=(
                "import unittest\nfrom solution import mul\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self):\n        self.assertEqual(mul(3, 4), 12)\n"
            ),
        )

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def test_repair_debate_resume_and_report(self):
        client = FakeClient({
            "m-small": [
                _ok_resp("def mul(a, b): return a + b", wall=0.4),
                _ok_resp("def mul(a, b): return a * b", wall=0.6),
                # debate phase: attempt 1 fails, critic runs, attempt 2 passes
                _ok_resp("def mul(a, b): return 0", wall=0.3),
                ChatResponse("Use multiplication.", "", "stop", 10, 10, 50_000_000, 0, 50_000_000, 0.2),
                _ok_resp("def mul(a, b): return a * b", wall=0.5),
            ],
            "m-big": [
                _ok_resp("def mul(a, b): return a * b", wall=0.8),
            ],
        })
        phases = [
            PhaseSpec(model="m-big", strategy="oneshot", max_attempts=1, label="big | 1-shot"),
            PhaseSpec(model="m-small", strategy="repair", max_attempts=4, label="small | repair-4"),
            PhaseSpec(model="m-small", strategy="debate", max_attempts=3, label="small | debate-3"),
        ]
        summary = execute_run(
            client=client,
            tasks=[self.task],
            phases=phases,
            out_dir=self.out,
            cooldown_seconds=0.0,
            use_caffeinate=False,
        )
        self.assertEqual(summary["new_attempts"], 5)
        self.assertFalse(summary["hit_budget"])
        self.assertTrue((self.out / "report.md").exists())
        self.assertTrue((self.out / "report.html").exists())
        self.assertTrue((self.out / "chart_time.svg").exists())
        self.assertTrue((self.out / "chart_attempts.svg").exists())

        # Re-running against same out_dir should resume cleanly with 0 new attempts.
        calls_before = len(client.calls)
        summary2 = execute_run(
            client=client,
            tasks=[self.task],
            phases=phases,
            out_dir=self.out,
            cooldown_seconds=0.0,
            use_caffeinate=False,
        )
        self.assertEqual(summary2["new_attempts"], 0)
        self.assertEqual(len(client.calls), calls_before)

        recs = load_records(self.out / "results.jsonl")
        self.assertEqual(len(recs), 5)
        artifacts = generate_all_reports(recs, [self.task], self.out, phases=phases)
        self.assertIn("small | repair-4", str(artifacts["terminal_summary"]))
        md_text = (self.out / "report.md").read_text(encoding="utf-8")
        self.assertIn("small \\| repair-4", md_text)

        # Verify debate recorded the critic call.
        debate_win = [r for r in recs if r.strategy == "debate" and r.passed][0]
        self.assertEqual(debate_win.extra_calls, 1)

    def test_duplicate_loop_breaker_and_traces(self):
        broken = "def mul(a, b): return a + b"
        fixed = "def mul(a, b): return a * b"
        client = FakeClient({
            "m-small": [
                _ok_resp(broken, wall=0.2),  # #1: first failure
                _ok_resp(broken, wall=0.2),  # #2: dup streak=1 -> next call gets temp bump + warning
                _ok_resp(broken, wall=0.2),  # #3: dup streak=2 -> next call gets temp bump + fresh restart
                _ok_resp(fixed, wall=0.2),   # #4: passes
            ]
        })
        phases = [PhaseSpec(model="m-small", strategy="repair", max_attempts=5, label="small | repair-5", temperature=0.3)]
        summary = execute_run(
            client=client,
            tasks=[self.task],
            phases=phases,
            out_dir=self.out,
            cooldown_seconds=0.0,
            use_caffeinate=False,
            round_robin=True,
            save_traces=True,
        )
        self.assertEqual(summary["new_attempts"], 4)
        recs = load_records(self.out / "results.jsonl")
        self.assertEqual([r.duplicate_of_prior for r in recs], [False, True, True, False])
        self.assertAlmostEqual(recs[0].temperature, 0.3)
        self.assertAlmostEqual(recs[1].temperature, 0.3)
        self.assertAlmostEqual(recs[2].temperature, 0.55)
        self.assertAlmostEqual(recs[3].temperature, 0.8)
        # Call #3 (index 2) gets duplicate warning; call #4 (index 3) does fresh restart (no old broken code).
        self.assertIn("EXACT SAME code", client.calls[2]["messages"][1]["content"])
        self.assertIn("Start completely fresh", client.calls[3]["messages"][1]["content"])
        self.assertNotIn(broken, client.calls[3]["messages"][1]["content"])
        traces = (self.out / "traces.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(traces), 4)
        import json as _json
        first_trace = _json.loads(traces[0])
        self.assertEqual(first_trace["eval_count"], 50)
        self.assertIn("temperature", first_trace)
        rep_md = (self.out / "report.md").read_text(encoding="utf-8")
        self.assertIn("Avg Best Test %", rep_md)
        self.assertIn("| 2 |", rep_md)

    def test_hybrid_escalation_best_anchor_and_repeat_penalty(self):
        # Task with 2 tests so try 1 gets 1/2 (best), try 2 regresses to 0/2,
        # try 3 calls critic anchored on try 1's code (and repeats try 2 -> dup_streak=1),
        # try 4 ALSO keeps best_code + critic (does not discard code blindly; repeats -> dup_streak=2),
        # try 5 triggers clean-slate restart carrying PITFALL_TAG at temp >= 0.7 and passes!
        two_test_task = Task(
            task_id="two_t",
            title="Two",
            difficulty="easy",
            category="test",
            prompt="Write double(x) returning 2 * x.",
            tests=(
                "import unittest\nfrom solution import double\n"
                "class T(unittest.TestCase):\n"
                "    def test_zero(self): self.assertEqual(double(0), 0)\n"
                "    def test_pos(self): self.assertEqual(double(3), 6)\n"
            ),
        )
        client = FakeClient({
            "m-small": [
                # try 1: passes test_zero (1/2) -> saved as best_code!
                _ok_resp("def double(x): return 0  # BEST_ANCHOR"),
                # try 2 (direct repair): regresses to 0/2
                _ok_resp("def double(x): return 999  # REGRESSED"),
                # try 3 critic call:
                ChatResponse("PITFALL_TAG: multiply by 2, do not return constant.", "", "stop", 10, 12, 50_000_000, 0, 50_000_000, 0.1),
                # try 3 refine: repeats try 2 -> dup_streak == 1
                _ok_resp("def double(x): return 999  # REGRESSED"),
                # try 4 critic call (still anchored on BEST_ANCHOR, no blind code discard!):
                ChatResponse("PITFALL_TAG: still must multiply by 2.", "", "stop", 10, 12, 50_000_000, 0, 50_000_000, 0.1),
                # try 4 refine: repeats try 2 again -> dup_streak == 2
                _ok_resp("def double(x): return 999  # REGRESSED"),
                # try 5 clean-slate restart (dup_streak >= 2): carries PITFALL_TAG, omits REGRESSED
                _ok_resp("def double(x): return x * 2"),
            ]
        })
        phases = [
            PhaseSpec(
                model="m-small",
                strategy="hybrid",
                max_attempts=6,
                label="small | hybrid-6",
                temperature=0.25,
                repeat_penalty=1.12,
            )
        ]
        summary = execute_run(
            client=client,
            tasks=[two_test_task],
            phases=phases,
            out_dir=self.out,
            cooldown_seconds=0.0,
            use_caffeinate=False,
            round_robin=True,
        )
        self.assertEqual(summary["new_attempts"], 5)
        recs = load_records(self.out / "results.jsonl")
        self.assertTrue(recs[-1].passed)
        # Try 3 and Try 4 both used critic anchored on BEST_ANCHOR (not REGRESSED)
        self.assertEqual(recs[2].extra_calls, 1)
        self.assertEqual(recs[3].extra_calls, 1)
        for idx in (2, 4):
            self.assertIn("BEST_ANCHOR", client.calls[idx]["messages"][1]["content"])
            self.assertNotIn("REGRESSED", client.calls[idx]["messages"][1]["content"])
        # Try 5 clean-slate restart (only after dup_streak >= 2) received PITFALL_TAG and bumped temp >= 0.7
        restart_call = client.calls[6]
        self.assertIn("PITFALL_TAG", restart_call["messages"][1]["content"])
        self.assertNotIn("REGRESSED", restart_call["messages"][1]["content"])
        self.assertGreaterEqual(restart_call["kwargs"]["temperature"], 0.7)
        # repeat_penalty forwarded on every call
        for c in client.calls:
            self.assertEqual(c["kwargs"].get("repeat_penalty"), 1.12)

    def test_round_robin_order(self):
        t2 = Task(
            task_id="tiny_sub",
            title="Sub",
            difficulty="easy",
            category="test",
            prompt="Write sub(a, b).",
            tests=(
                "import unittest\nfrom solution import sub\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self):\n        self.assertEqual(sub(5, 2), 3)\n"
            ),
        )
        client = FakeClient({
            "m-small": [
                _ok_resp("def mul(a, b): return 0"),
                _ok_resp("def sub(a, b): return 0"),
                _ok_resp("def mul(a, b): return a * b"),
                _ok_resp("def sub(a, b): return a - b"),
            ]
        })
        phases = [PhaseSpec(model="m-small", strategy="repair", max_attempts=3, label="small | rr")]
        execute_run(
            client=client,
            tasks=[self.task, t2],
            phases=phases,
            out_dir=self.out,
            cooldown_seconds=0.0,
            use_caffeinate=False,
            round_robin=True,
        )
        recs = load_records(self.out / "results.jsonl")
        order = [(r.task_id, r.attempt_index) for r in recs]
        self.assertEqual(order, [("tiny_mul", 1), ("tiny_sub", 1), ("tiny_mul", 2), ("tiny_sub", 2)])

    def test_until_parser_and_zero_budget_exit(self):
        from datetime import datetime

        # 02:50 -> 05:50 same morning = 3 hours
        self.assertAlmostEqual(parse_until_seconds("05:50", now=datetime(2026, 12, 19, 2, 50)), 3 * 3600.0)
        # 05:55 -> 05:50 already passed (within 3h) = 0.0
        self.assertEqual(parse_until_seconds("05:50", now=datetime(2026, 12, 19, 5, 55)), 0.0)
        # 23:00 -> 05:50 next morning = 6h50m
        self.assertAlmostEqual(parse_until_seconds("05:50", now=datetime(2026, 12, 19, 23, 0)), (6 * 60 + 50) * 60.0)
        with self.assertRaises(ValueError):
            parse_until_seconds("25:00")

        client = FakeClient({"m-small": [_ok_resp("def mul(a, b): return a * b")]})
        summary = execute_run(
            client=client,
            tasks=[self.task],
            phases=[PhaseSpec(model="m-small", strategy="oneshot", max_attempts=1, label="s")],
            out_dir=self.out,
            budget_seconds=0.0,
            cooldown_seconds=0.0,
            use_caffeinate=False,
        )
        self.assertEqual(summary["new_attempts"], 0)
        self.assertEqual(len(client.calls), 0)

    def test_output_dir_lock_blocks_concurrent_run(self):
        import fcntl

        self.out.mkdir(parents=True, exist_ok=True)
        lock_file = (self.out / ".lock").open("w", encoding="utf-8")
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            client = FakeClient({"m-small": [_ok_resp("def mul(a, b): return a * b")]})
            with self.assertRaises(RuntimeError):
                execute_run(
                    client=client,
                    tasks=[self.task],
                    phases=[PhaseSpec(model="m-small", strategy="oneshot", max_attempts=1, label="s")],
                    out_dir=self.out,
                    cooldown_seconds=0.0,
                    use_caffeinate=False,
                )
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()

    def test_cross_model_critic_in_hybrid(self):
        client = FakeClient(
            {
                "m-small": [
                    _ok_resp("def mul(a, b): return a + b"),
                    _ok_resp("def mul(a, b): return a - b"),
                    _ok_resp("def mul(a, b): return a * b"),
                ],
                "m-critic": [
                    ChatResponse("Use multiplication instead of subtraction.", "", "stop", 10, 12, 50_000_000, 0, 50_000_000, 0.1),
                ],
            },
            models=["m-small", "m-critic"],
        )
        phases = [
            PhaseSpec(
                model="m-small",
                critic_model="m-critic",
                strategy="hybrid",
                max_attempts=4,
                label="small+critic | hybrid-4",
                temperature=0.25,
                repeat_penalty=1.03,
            )
        ]
        summary = execute_run(
            client=client,
            tasks=[self.task],
            phases=phases,
            out_dir=self.out,
            cooldown_seconds=0.0,
            use_caffeinate=False,
            round_robin=True,
        )
        self.assertEqual(summary["new_attempts"], 3)
        models_called = [c["model"] for c in client.calls]
        self.assertEqual(models_called, ["m-small", "m-small", "m-critic", "m-small"])
        self.assertEqual(client.calls[2]["kwargs"].get("think"), False)

    def test_decompose_plan_then_code_and_dedupe_report(self):
        client = FakeClient(
            {
                "m-small": [
                    _ok_resp("def mul(a, b): return a + b"),
                    _ok_resp("def mul(a, b): return a * b"),
                ],
                "m-planner": [
                    ChatResponse("PLAN_CHECKLIST: 1. helper multiply 2. handle negatives", "", "stop", 10, 15, 50_000_000, 0, 50_000_000, 0.1),
                ],
            },
            models=["m-small", "m-planner"],
        )
        phases = [
            PhaseSpec(
                model="m-small",
                critic_model="m-planner",
                strategy="decompose",
                max_attempts=3,
                label="small+planner | decompose-3",
                temperature=0.25,
                repeat_penalty=1.03,
            )
        ]
        summary = execute_run(
            client=client,
            tasks=[self.task],
            phases=phases,
            out_dir=self.out,
            cooldown_seconds=0.0,
            use_caffeinate=False,
            round_robin=True,
        )
        self.assertEqual(summary["new_attempts"], 2)
        self.assertEqual([c["model"] for c in client.calls], ["m-planner", "m-small", "m-small"])
        self.assertIn("PLAN_CHECKLIST", client.calls[1]["messages"][1]["content"])
        recs = load_records(self.out / "results.jsonl")
        self.assertEqual(recs[0].extra_calls, 1)
        self.assertTrue(recs[1].passed)
        # Report deduplicates duplicate (strategy_label, task_id, attempt_index) rows cleanly
        doubled = recs + recs
        artifacts = generate_all_reports(doubled, [self.task], self.out, phases=phases)
        summaries = artifacts["summaries"]
        self.assertEqual(summaries[0].total_attempts, 2)

    def test_critic_timeout_default_300_and_error_logged(self):
        import json as _json
        client = FakeClient(
            {
                "m-small": [
                    _ok_resp("def mul(a, b): return a + b"),
                    _ok_resp("def mul(a, b): return a - b"),
                    _ok_resp("def mul(a, b): return a * b"),
                ],
                "m-critic": [
                    ChatResponse("", "", "error", 0, 0, 0, 0, 0, 300.0, error="TimeoutError: timed out"),
                ],
            },
            models=["m-small", "m-critic"],
        )
        phases = [
            PhaseSpec(
                model="m-small",
                critic_model="m-critic",
                strategy="hybrid",
                max_attempts=4,
                label="small+14b | hybrid-4",
                temperature=0.25,
            )
        ]
        execute_run(
            client=client,
            tasks=[self.task],
            phases=phases,
            out_dir=self.out,
            cooldown_seconds=0.0,
            use_caffeinate=False,
            round_robin=True,
            save_traces=True,
        )
        # Critic call on try 3 received timeout_seconds == 300.0 (not 120.0)
        critic_call = client.calls[2]
        self.assertEqual(critic_call["model"], "m-critic")
        self.assertEqual(critic_call["kwargs"]["timeout_seconds"], 300.0)
        # Generator fell back cleanly to repair (did NOT receive "(critic returned empty)")
        gen_call = client.calls[3]
        self.assertNotIn("(critic returned empty)", gen_call["messages"][1]["content"])
        # critic_error explicitly recorded in results.jsonl and traces.jsonl
        recs = load_records(self.out / "results.jsonl")
        self.assertEqual(recs[2].critic_error, "TimeoutError: timed out")
        self.assertTrue(recs[2].passed)
        traces = [_json.loads(l) for l in (self.out / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(traces[2]["critic_error"], "TimeoutError: timed out")
        self.assertEqual(traces[2]["critic_model"], "m-critic")


class TestAllBenchmarkTasks(unittest.TestCase):
    def test_unique_ids_and_all_references_pass(self):
        ids = [t.task_id for t in TASKS]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs")
        self.assertEqual(len(TASKS), 20)
        work = SCRATCH / "bench_verify"
        try:
            for t in TASKS:
                self.assertIn(t.task_id, REFERENCE_SOLUTIONS, msg=f"Missing ref for {t.task_id}")
                ok = verify_solution(t, REFERENCE_SOLUTIONS[t.task_id], work)
                self.assertTrue(ok.passed, msg=f"Reference failed {t.task_id}:\n{ok.feedback}")
                bad = verify_solution(t, "# empty\n", work)
                self.assertFalse(bad.passed, msg=f"Empty solution unexpectedly passed {t.task_id}")
        finally:
            shutil.rmtree(work, ignore_errors=True)


    def test_exp2_presets_valid(self):
        from sleep_scale.runner import build_preset_phases

        valid_ids = {t.task_id for t in TASKS}
        for name, exp_pred in (("exp2", 4096), ("exp2-short", 4096), ("exp3", 3072), ("exp3-4b", 3072), ("exp6-decompose", 3072)):
            phases, subset, budget = build_preset_phases(name)
            self.assertGreater(len(phases), 0)
            self.assertIsNotNone(budget)
            if subset is not None:
                self.assertTrue(set(subset).issubset(valid_ids), f"Unknown task in {name}")
            for p in phases:
                self.assertEqual(p.num_predict, exp_pred)


if __name__ == "__main__":
    unittest.main()
