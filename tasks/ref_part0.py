from __future__ import annotations

REF_PART0: dict[str, str] = {
    "slugify_unique": r'''
import re
import unicodedata

def slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_only).strip("-")
    return slug or "item"

def dedupe_slugs(titles: list[str]) -> list[str]:
    seen = set()
    out = []
    for title in titles:
        base = slugify(title)
        cand = base
        n = 2
        while cand in seen:
            cand = f"{base}-{n}"
            n += 1
        seen.add(cand)
        out.append(cand)
    return out
''',
    "roman_codec": r'''
_VALS = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
    (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
    (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]
_MAP = {sym: val for val, sym in _VALS}

def to_roman(n: int) -> str:
    if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= 3999):
        raise ValueError(f"Invalid integer for Roman numeral: {n!r}")
    out = []
    rem = n
    for val, sym in _VALS:
        cnt, rem = divmod(rem, val)
        if cnt:
            out.append(sym * cnt)
    return "".join(out)

def from_roman(s: str) -> int:
    if not isinstance(s, str) or not s:
        raise ValueError("Empty or non-string Roman numeral")
    i = 0
    total = 0
    n = len(s)
    while i < n:
        if i + 1 < n and s[i:i+2] in _MAP:
            total += _MAP[s[i:i+2]]
            i += 2
        elif s[i] in _MAP:
            total += _MAP[s[i]]
            i += 1
        else:
            raise ValueError(f"Invalid Roman numeral char at {i}: {s!r}")
    if not (1 <= total <= 3999) or to_roman(total) != s:
        raise ValueError(f"Non-canonical Roman numeral: {s!r}")
    return total
''',
    "flatten_json": r'''
def flatten_dict(data: dict, sep: str = ".") -> dict:
    out = {}
    def walk(cur: dict, prefix: str):
        for k, v in cur.items():
            if not isinstance(k, str) or sep in k:
                raise ValueError(f"Invalid key: {k!r}")
            full = f"{prefix}{sep}{k}" if prefix else k
            if isinstance(v, dict):
                if v:
                    walk(v, full)
                else:
                    out[full] = {}
            else:
                out[full] = v
    walk(data, "")
    return out

def unflatten_dict(flat: dict, sep: str = ".") -> dict:
    root = {}
    for k, v in flat.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"Invalid key: {k!r}")
        parts = k.split(sep)
        if any(p == "" for p in parts):
            raise ValueError(f"Empty key segment in: {k!r}")
        cur = root
        for p in parts[:-1]:
            if p not in cur:
                cur[p] = {}
            elif not isinstance(cur[p], dict):
                raise ValueError(f"Conflicting key path at: {p!r}")
            cur = cur[p]
        leaf = parts[-1]
        if leaf in cur:
            raise ValueError(f"Conflicting key path at: {k!r}")
        cur[leaf] = v
    return root
''',
    "csv_lite": r'''
def parse_csv(text: str) -> list[list[str]]:
    if not text:
        return []
    rows = []
    i = 0
    n = len(text)
    while i < n:
        row = []
        while True:
            if i < n and text[i] == '"':
                i += 1
                buf = []
                while True:
                    if i >= n:
                        raise ValueError("Unclosed quoted field")
                    ch = text[i]
                    if ch == '"':
                        if i + 1 < n and text[i + 1] == '"':
                            buf.append('"')
                            i += 2
                        else:
                            i += 1
                            break
                    else:
                        buf.append(ch)
                        i += 1
                row.append("".join(buf))
                if i < n and text[i] not in (",", "\r", "\n"):
                    raise ValueError(f"Unexpected char after closing quote: {text[i]!r}")
            else:
                start = i
                while i < n and text[i] not in (",", "\r", "\n"):
                    if text[i] == '"':
                        raise ValueError("Quote inside unquoted field")
                    i += 1
                row.append(text[start:i])
            if i < n and text[i] == ",":
                i += 1
                continue
            if i < n and text[i] == "\r":
                i += 1
                if i < n and text[i] == "\n":
                    i += 1
            elif i < n and text[i] == "\n":
                i += 1
            break
        rows.append(row)
    return rows
''',
}
