from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Task:
    """A self-contained, verifiable Python coding task."""

    task_id: str
    title: str
    difficulty: str  # "easy-tricky" | "medium" | "hard"
    category: str
    prompt: str
    tests: str
    timeout_seconds: float = 5.0


@dataclass(frozen=True)
class ChatResponse:
    """Normalized response from Ollama /api/chat."""

    content: str
    thinking: str
    done_reason: str
    prompt_eval_count: int
    eval_count: int
    eval_duration_ns: int
    load_duration_ns: int
    total_duration_ns: int
    wall_seconds: float
    error: str | None = None

    @property
    def tokens_per_second(self) -> float:
        if self.eval_count <= 0:
            return 0.0
        if self.eval_duration_ns > 0:
            return self.eval_count / (self.eval_duration_ns / 1_000_000_000)
        if self.wall_seconds > 0:
            return self.eval_count / self.wall_seconds
        return 0.0


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of running a candidate solution against a task's unit tests."""

    passed: bool
    tests_run: int
    tests_passed: int
    tests_failed: int
    tests_errored: int
    timed_out: bool
    wall_seconds: float
    feedback: str
    error_kind: str  # "ok" | "no_code" | "syntax" | "assertion" | "runtime" | "timeout" | "infra"


@dataclass
class AttemptRecord:
    """One checkpointed attempt saved as a single JSONL line."""

    run_id: str
    timestamp_utc: str
    model: str
    strategy: str
    strategy_label: str
    task_id: str
    difficulty: str
    attempt_index: int  # 1-based
    max_attempts: int
    think_enabled: bool | None
    temperature: float
    seed: int | None
    passed: bool
    error_kind: str
    tests_run: int
    tests_passed: int
    tests_failed: int
    tests_errored: int
    timed_out: bool
    done_reason: str
    prompt_tokens: int
    eval_tokens: int
    thinking_chars: int
    content_chars: int
    code_chars: int
    llm_wall_seconds: float
    eval_duration_seconds: float
    load_duration_seconds: float
    verify_wall_seconds: float
    cumulative_task_seconds: float
    tokens_per_second: float
    extra_calls: int = 0  # e.g. critic calls in debate strategy
    extra_eval_tokens: int = 0
    extra_wall_seconds: float = 0.0
    feedback_snippet: str = ""
    client_error: str | None = None
    critic_error: str | None = None
    code_hash: str = ""
    duplicate_of_prior: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AttemptRecord":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


@dataclass(frozen=True)
class PhaseSpec:
    """One (model, strategy) stage executed inside a benchmark run."""

    model: str
    strategy: str  # "oneshot" | "best_of_n" | "repair" | "debate" | "hybrid" | "decompose"
    max_attempts: int
    label: str
    temperature: float = 0.2
    think: bool | None = None  # None = omit param (model default), True/False = explicit
    num_ctx: int = 8192
    num_predict: int = 3072
    task_ids: tuple[str, ...] | None = None  # None = all selected tasks
    max_phase_seconds: float | None = None
    request_timeout: float | None = None
    critic_timeout: float = 300.0
    repeat_penalty: float | None = None
    critic_model: str | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)
