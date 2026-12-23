from __future__ import annotations

import re

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_FENCED_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def split_inline_thinking(text: str) -> tuple[str, str]:
    """Separate inline <think>...</think> blocks if a model emits them in content."""
    if not text:
        return "", ""
    matches = _THINK_TAG_RE.findall(text)
    thinking = "\n\n".join(
        re.sub(r"</?think>", "", m, flags=re.IGNORECASE).strip() for m in matches
    ).strip()
    cleaned = _THINK_TAG_RE.sub("", text)
    if "<think>" in cleaned.lower():
        tail = _UNCLOSED_THINK_RE.search(cleaned)
        if tail:
            extra = re.sub(r"<think>", "", tail.group(0), flags=re.IGNORECASE).strip()
            thinking = f"{thinking}\n\n{extra}".strip() if thinking else extra
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip(), thinking


def extract_python_code(text: str) -> str:
    """Extract the most likely Python solution block from an LLM response."""
    if not text:
        return ""
    cleaned, _ = split_inline_thinking(text)
    if not cleaned:
        return ""

    blocks = _FENCED_RE.findall(cleaned)
    if blocks:
        py_blocks = [
            body.strip()
            for lang, body in blocks
            if lang.strip().lower() in ("python", "py", "python3") and body.strip()
        ]
        if py_blocks:
            return max(py_blocks, key=len)
        non_empty = [body.strip() for _, body in blocks if body.strip()]
        if non_empty:
            return max(non_empty, key=len)

    # Fallback: if there is an unclosed ```python fence, take everything after it.
    unclosed = re.search(r"```(?:python3?|py)?[ \t]*\r?\n(.*)$", cleaned, re.DOTALL | re.IGNORECASE)
    if unclosed:
        return unclosed.group(1).strip()

    # Fallback: raw Python starting at first import/def/class/from if prose precedes it.
    lines = cleaned.splitlines()
    for idx, line in enumerate(lines):
        if re.match(r"^(?:from\s+\S+\s+import|import\s+\S+|def\s+\w+|class\s+\w+|@\w+)", line):
            return "\n".join(lines[idx:]).strip()

    return ""
