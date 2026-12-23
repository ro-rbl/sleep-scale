from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .models import Task, VerificationResult

_RUNNER_SCRIPT = """import io
import json
import os
import sys
import traceback
import unittest

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

result_payload = {
    "passed": False,
    "tests_run": 0,
    "tests_passed": 0,
    "tests_failed": 0,
    "tests_errored": 0,
    "error_kind": "infra",
    "feedback": "",
}

try:
    import solution  # noqa: F401
except SyntaxError as exc:
    result_payload["error_kind"] = "syntax"
    result_payload["feedback"] = traceback.format_exc(limit=4)
    print(json.dumps(result_payload))
    sys.exit(0)
except Exception:
    result_payload["error_kind"] = "runtime"
    result_payload["feedback"] = traceback.format_exc(limit=6)
    print(json.dumps(result_payload))
    sys.exit(0)

try:
    import test_solution
except ImportError:
    result_payload["error_kind"] = "import_error"
    result_payload["feedback"] = traceback.format_exc(limit=6)
    print(json.dumps(result_payload))
    sys.exit(0)
except Exception:
    result_payload["error_kind"] = "infra"
    result_payload["feedback"] = "Failed importing tests:\\n" + traceback.format_exc(limit=6)
    print(json.dumps(result_payload))
    sys.exit(0)

suite = unittest.defaultTestLoader.loadTestsFromModule(test_solution)
stream = io.StringIO()
runner = unittest.TextTestRunner(stream=stream, verbosity=1)
res = runner.run(suite)

failed = len(res.failures)
errored = len(res.errors)
run_count = res.testsRun
passed_count = max(0, run_count - failed - errored)
ok = res.wasSuccessful() and run_count > 0

snippets = []
for test, tb in res.failures[:4]:
    lines = tb.strip().splitlines()
    short = "\\n".join(lines[-8:])
    snippets.append(f"FAIL {test.id()}:\\n{short}")
for test, tb in res.errors[:4]:
    lines = tb.strip().splitlines()
    short = "\\n".join(lines[-8:])
    snippets.append(f"ERROR {test.id()}:\\n{short}")

if ok:
    kind = "ok"
elif errored > 0:
    kind = "runtime"
elif failed > 0:
    kind = "assertion"
else:
    kind = "infra"

result_payload.update({
    "passed": ok,
    "tests_run": run_count,
    "tests_passed": passed_count,
    "tests_failed": failed,
    "tests_errored": errored,
    "error_kind": kind,
    "feedback": "\\n\\n".join(snippets),
})
print(json.dumps(result_payload))
"""


def _truncate(text: str, limit: int = 1800) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n... [truncated]"


def verify_solution(
    task: Task,
    code: str,
    work_root: Path,
    timeout_seconds: float | None = None,
) -> VerificationResult:
    """Run candidate Python code against task unit tests in an isolated subprocess."""
    if not code or not code.strip():
        return VerificationResult(
            passed=False,
            tests_run=0,
            tests_passed=0,
            tests_failed=0,
            tests_errored=0,
            timed_out=False,
            wall_seconds=0.0,
            feedback="No Python code block could be extracted from the model output.",
            error_kind="no_code",
        )

    limit = timeout_seconds if timeout_seconds is not None else task.timeout_seconds
    work_root.mkdir(parents=True, exist_ok=True)
    attempt_dir = work_root / f"verify_{task.task_id}_{uuid.uuid4().hex[:10]}"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    try:
        (attempt_dir / "solution.py").write_text(code, encoding="utf-8")
        (attempt_dir / "test_solution.py").write_text(task.tests, encoding="utf-8")
        runner_path = attempt_dir / "_runner.py"
        runner_path.write_text(_RUNNER_SCRIPT, encoding="utf-8")

        proc = subprocess.Popen(
            [sys.executable, "-B", "-I", str(runner_path)],
            cwd=str(attempt_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return VerificationResult(
                passed=False,
                tests_run=0,
                tests_passed=0,
                tests_failed=0,
                tests_errored=0,
                timed_out=True,
                wall_seconds=time.monotonic() - t0,
                feedback=f"Execution timed out after {limit:.1f}s (possible infinite loop or slow complexity).",
                error_kind="timeout",
            )

        wall = time.monotonic() - t0
        # The solution itself might print to stdout; parse the last JSON line.
        parsed = None
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue

        if parsed is None:
            combined = _truncate(f"exit={proc.returncode}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}")
            return VerificationResult(
                passed=False,
                tests_run=0,
                tests_passed=0,
                tests_failed=0,
                tests_errored=0,
                timed_out=False,
                wall_seconds=wall,
                feedback=combined or "Verifier exited without producing JSON output.",
                error_kind="infra",
            )

        return VerificationResult(
            passed=bool(parsed.get("passed", False)),
            tests_run=int(parsed.get("tests_run", 0)),
            tests_passed=int(parsed.get("tests_passed", 0)),
            tests_failed=int(parsed.get("tests_failed", 0)),
            tests_errored=int(parsed.get("tests_errored", 0)),
            timed_out=False,
            wall_seconds=wall,
            feedback=_truncate(str(parsed.get("feedback") or "")),
            error_kind=str(parsed.get("error_kind") or "infra"),
        )
    finally:
        shutil.rmtree(attempt_dir, ignore_errors=True)
