from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from .code_extract import split_inline_thinking
from .models import ChatResponse


class ChatClient(Protocol):
    """Minimal protocol so tests can swap in a deterministic fake client."""

    def list_models(self) -> list[str]: ...

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        seed: int | None = None,
        num_ctx: int = 8192,
        num_predict: int = 3072,
        think: bool | None = None,
        repeat_penalty: float | None = None,
        keep_alive: str = "15m",
        timeout_seconds: float = 300.0,
    ) -> ChatResponse: ...


def resolve_ollama_host(host: str | None = None) -> str:
    """Resolve Ollama base URL from CLI flag or OLLAMA_HOST without hardcoding."""
    raw = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


class OllamaClient:
    """Zero-dependency HTTP client for Ollama's local REST API."""

    def __init__(self, host: str | None = None) -> None:
        self.host = resolve_ollama_host(host)

    def _request_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout_seconds: float = 30.0,
    ) -> dict[str, Any]:
        url = f"{self.host}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace")
            if status >= 400:
                raise RuntimeError(f"HTTP {status}: {body[:300]}")
            return json.loads(body)

    @staticmethod
    def _error_response(wall: float, message: str) -> ChatResponse:
        return ChatResponse(
            content="",
            thinking="",
            done_reason="error",
            prompt_eval_count=0,
            eval_count=0,
            eval_duration_ns=0,
            load_duration_ns=0,
            total_duration_ns=0,
            wall_seconds=wall,
            error=message,
        )

    def list_models(self) -> list[str]:
        data = self._request_json("/api/tags", timeout_seconds=15.0)
        models = data.get("models", [])
        return [str(m["name"]) for m in models if isinstance(m, dict) and "name" in m]

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        seed: int | None = None,
        num_ctx: int = 8192,
        num_predict: int = 3072,
        think: bool | None = None,
        repeat_penalty: float | None = None,
        keep_alive: str = "15m",
        timeout_seconds: float = 300.0,
    ) -> ChatResponse:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        if seed is not None:
            options["seed"] = seed
        if repeat_penalty is not None:
            options["repeat_penalty"] = repeat_penalty

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": options,
        }
        if think is not None:
            payload["think"] = think

        t0 = time.monotonic()
        try:
            data = self._request_json("/api/chat", payload=payload, timeout_seconds=timeout_seconds)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if exc.code == 400 and "think" in payload and "think" in err_body.lower():
                payload.pop("think", None)
                try:
                    data = self._request_json("/api/chat", payload=payload, timeout_seconds=timeout_seconds)
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError, OSError) as exc2:
                    return self._error_response(time.monotonic() - t0, f"{type(exc2).__name__}: {exc2}")
            else:
                return self._error_response(time.monotonic() - t0, f"HTTPError {exc.code}: {err_body[:240] or exc}")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError, OSError) as exc:
            return self._error_response(time.monotonic() - t0, f"{type(exc).__name__}: {exc}")

        wall = time.monotonic() - t0
        msg = data.get("message") or {}
        raw_content = str(msg.get("content") or "")
        field_thinking = str(msg.get("thinking") or "").strip()
        cleaned_content, inline_thinking = split_inline_thinking(raw_content)
        thinking = field_thinking or inline_thinking

        return ChatResponse(
            content=cleaned_content,
            thinking=thinking,
            done_reason=str(data.get("done_reason") or ""),
            prompt_eval_count=int(data.get("prompt_eval_count") or 0),
            eval_count=int(data.get("eval_count") or 0),
            eval_duration_ns=int(data.get("eval_duration_ns") or 0),
            load_duration_ns=int(data.get("load_duration_ns") or 0),
            total_duration_ns=int(data.get("total_duration_ns") or 0),
            wall_seconds=wall,
            error=None,
        )
