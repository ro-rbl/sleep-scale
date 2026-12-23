from __future__ import annotations

REF_PART1: dict[str, str] = {
    "semver_range": r'''
import re

_NUM_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")
_PRE_RE = re.compile(r"^[0-9A-Za-z-]+$")
_COMP_RE = re.compile(r"^(>=|<=|>|<|=|~|\^)?(.+)$")

def parse_semver(s: str):
    if not isinstance(s, str) or not s or s != s.strip():
        raise ValueError(f"Invalid semver: {s!r}")
    main = s
    if "+" in main:
        main, build = main.split("+", 1)
        if not build:
            raise ValueError(f"Empty build metadata: {s!r}")
        for part in build.split("."):
            if not part or not _PRE_RE.match(part):
                raise ValueError(f"Invalid build metadata: {s!r}")
    pre_tuple = ()
    if "-" in main:
        main, pre = main.split("-", 1)
        if not pre:
            raise ValueError(f"Empty prerelease: {s!r}")
        items = []
        for ident in pre.split("."):
            if not ident or not _PRE_RE.match(ident):
                raise ValueError(f"Invalid prerelease ident: {s!r}")
            if ident.isdigit():
                if not _NUM_RE.match(ident):
                    raise ValueError(f"Leading zero in prerelease: {s!r}")
                items.append(int(ident))
            else:
                items.append(ident)
        pre_tuple = tuple(items)
    parts = main.split(".")
    if len(parts) != 3 or not all(_NUM_RE.match(p) for p in parts):
        raise ValueError(f"Invalid version core: {s!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]), pre_tuple)

def _cmp_semver(a, b) -> int:
    if a[:3] != b[:3]:
        return -1 if a[:3] < b[:3] else 1
    pa, pb = a[3], b[3]
    if not pa and not pb:
        return 0
    if not pa:
        return 1
    if not pb:
        return -1
    for xa, xb in zip(pa, pb):
        if xa == xb:
            continue
        if isinstance(xa, int) and isinstance(xb, int):
            return -1 if xa < xb else 1
        if isinstance(xa, int):
            return -1
        if isinstance(xb, int):
            return 1
        return -1 if xa < xb else 1
    if len(pa) == len(pb):
        return 0
    return -1 if len(pa) < len(pb) else 1

def _expand(tok: str):
    m = _COMP_RE.match(tok)
    if not m:
        raise ValueError(f"Invalid comparator: {tok!r}")
    op = m.group(1) or "="
    ver = parse_semver(m.group(2))
    M, mi, p, _ = ver
    if op == "~":
        return [(">=", ver), ("<", (M, mi + 1, 0, ()))], ver
    if op == "^":
        if M > 0:
            hi = (M + 1, 0, 0, ())
        elif mi > 0:
            hi = (0, mi + 1, 0, ())
        else:
            hi = (0, 0, p + 1, ())
        return [(">=", ver), ("<", hi)], ver
    return [(op, ver)], ver

def _check(v, op, target) -> bool:
    c = _cmp_semver(v, target)
    if op == "=":
        return c == 0
    if op == ">":
        return c > 0
    if op == ">=":
        return c >= 0
    if op == "<":
        return c < 0
    if op == "<=":
        return c <= 0
    raise ValueError(op)

def satisfies(version: str, range_expr: str) -> bool:
    v = parse_semver(version)
    if not isinstance(range_expr, str) or not range_expr.strip():
        raise ValueError("Empty range")
    clauses = range_expr.split("||")
    parsed_clauses = []
    for cl in clauses:
        toks = cl.strip().split()
        if not toks:
            raise ValueError(f"Empty clause in {range_expr!r}")
        expanded = []
        raw_vers = []
        for t in toks:
            pairs, rv = _expand(t)
            expanded.extend(pairs)
            raw_vers.append(rv)
        parsed_clauses.append((expanded, raw_vers))
    for expanded, raw_vers in parsed_clauses:
        if all(_check(v, op, tv) for op, tv in expanded):
            if v[3]:
                if any(rv[3] and rv[:3] == v[:3] for rv in raw_vers):
                    return True
            else:
                return True
    return False
''',
    "lru_ttl_cache": r'''
import time
from collections import OrderedDict

class LRUTTLCache:
    def __init__(self, capacity: int, clock=None):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0:
            raise ValueError("capacity must be int >= 0")
        self._cap = capacity
        self._clock = clock if clock is not None else time.monotonic
        self._data = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def _is_expired(self, exp, now: float) -> bool:
        return exp is not None and now >= exp

    def _purge(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._data.items() if self._is_expired(exp, now)]
        for k in expired:
            del self._data[k]
            self._expirations += 1

    def get(self, key, default=None):
        now = float(self._clock())
        item = self._data.get(key)
        if item is None:
            self._misses += 1
            return default
        val, exp = item
        if self._is_expired(exp, now):
            del self._data[key]
            self._expirations += 1
            self._misses += 1
            return default
        self._data.move_to_end(key)
        self._hits += 1
        return val

    def put(self, key, value, ttl=None) -> None:
        now = float(self._clock())
        self._purge(now)
        if ttl is not None and ttl <= 0:
            if key in self._data:
                del self._data[key]
                self._expirations += 1
            return
        if self._cap == 0:
            return
        exp = (now + ttl) if ttl is not None else None
        if key in self._data:
            self._data[key] = (value, exp)
            self._data.move_to_end(key)
            return
        if len(self._data) >= self._cap:
            self._data.popitem(last=False)
            self._evictions += 1
        self._data[key] = (value, exp)

    def delete(self, key) -> bool:
        now = float(self._clock())
        item = self._data.get(key)
        if item is None:
            return False
        _, exp = item
        del self._data[key]
        if self._is_expired(exp, now):
            self._expirations += 1
            return False
        return True

    def size(self) -> int:
        self._purge(float(self._clock()))
        return len(self._data)

    def stats(self) -> dict:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "expirations": self._expirations,
        }
''',
    "interval_subtract": r'''
def normalize_intervals(intervals):
    valid = sorted((s, e) for s, e in intervals if s < e)
    out = []
    for s, e in valid:
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out

def subtract_intervals(base, remove):
    b = normalize_intervals(base)
    r = normalize_intervals(remove)
    out = []
    j = 0
    for bs, be in b:
        cur = bs
        while j < len(r) and r[j][1] <= cur:
            j += 1
        k = j
        while k < len(r) and r[k][0] < be:
            rs, re = r[k]
            if rs > cur:
                out.append((cur, rs))
            cur = max(cur, re)
            if cur >= be:
                break
            k += 1
        if cur < be:
            out.append((cur, be))
    return out

def _intersect_two(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if s < e:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out

def intersect_all(lists):
    if not lists:
        return []
    acc = normalize_intervals(lists[0])
    for lst in lists[1:]:
        acc = _intersect_two(acc, normalize_intervals(lst))
        if not acc:
            return []
    return acc
''',
    "rle_escape": r'''
def _esc(ch: str) -> str:
    if ch == "\\" or ("0" <= ch <= "9"):
        return "\\" + ch
    return ch

def encode_rle(s: str) -> str:
    if not s:
        return ""
    out = []
    cur = s[0]
    cnt = 1
    for ch in s[1:]:
        if ch == cur:
            cnt += 1
        else:
            out.append(_esc(cur) if cnt == 1 else f"{cnt}{_esc(cur)}")
            cur = ch
            cnt = 1
    out.append(_esc(cur) if cnt == 1 else f"{cnt}{_esc(cur)}")
    return "".join(out)

def decode_rle(s: str) -> str:
    out = []
    i = 0
    n = len(s)
    while i < n:
        cnt = 1
        if "0" <= s[i] <= "9":
            if s[i] == "0":
                raise ValueError("Leading zero count")
            j = i
            while j < n and "0" <= s[j] <= "9":
                j += 1
            cnt = int(s[i:j])
            if cnt < 2:
                raise ValueError("Count must be >= 2")
            i = j
            if i >= n:
                raise ValueError("Dangling count")
        ch = s[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError("Dangling backslash")
            nxt = s[i + 1]
            if nxt != "\\" and not ("0" <= nxt <= "9"):
                raise ValueError(f"Invalid escape: \\{nxt}")
            ch = nxt
            i += 2
        else:
            i += 1
        out.append(ch * cnt)
    return "".join(out)
''',
    "expr_eval": r'''
import re

_TOK_RE = re.compile(
    r"\s*(?:(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|\d+)"
    r"|([A-Za-z_][A-Za-z0-9_]*)"
    r"|(\*\*|//|[+\-*/%(),]))"
)

def _tokenize(s: str):
    pos = 0
    toks = []
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _TOK_RE.match(s, pos)
        if not m:
            raise ValueError(f"Unexpected char at {pos}: {s[pos:]!r}")
        num, ident, op = m.groups()
        if num is not None:
            if "." in num or "e" in num or "E" in num:
                toks.append(("NUM", float(num)))
            else:
                toks.append(("NUM", int(num)))
        elif ident is not None:
            toks.append(("ID", ident))
        else:
            toks.append(("OP", op))
        pos = m.end()
    return toks

def eval_expr(expr: str, env=None):
    if not isinstance(expr, str):
        raise ValueError("expr must be str")
    env = env or {}
    toks = _tokenize(expr)
    if not toks:
        raise ValueError("Empty expression")
    idx = 0

    def peek():
        return toks[idx] if idx < len(toks) else None

    def consume(expected=None):
        nonlocal idx
        t = peek()
        if t is None:
            raise ValueError("Unexpected EOF")
        if expected is not None and t != expected:
            raise ValueError(f"Expected {expected}, got {t}")
        idx += 1
        return t

    def parse_add():
        val = parse_mul()
        while (t := peek()) in (("OP", "+"), ("OP", "-")):
            consume()
            rhs = parse_mul()
            val = val + rhs if t[1] == "+" else val - rhs
        return val

    def parse_mul():
        val = parse_unary()
        while (t := peek()) in (("OP", "*"), ("OP", "/"), ("OP", "//"), ("OP", "%")):
            consume()
            rhs = parse_unary()
            op = t[1]
            if op == "*":
                val = val * rhs
            else:
                if rhs == 0:
                    raise ValueError("Division by zero")
                if op == "/":
                    val = val / rhs
                elif op == "//":
                    val = val // rhs
                else:
                    val = val % rhs
        return val

    def parse_unary():
        t = peek()
        if t == ("OP", "+"):
            consume()
            return +parse_unary()
        if t == ("OP", "-"):
            consume()
            return -parse_unary()
        return parse_pow()

    def parse_pow():
        base = parse_atom()
        if peek() == ("OP", "**"):
            consume()
            exp = parse_unary()
            if base == 0 and exp < 0:
                raise ValueError("Zero to negative power")
            return base ** exp
        return base

    def parse_atom():
        t = peek()
        if t is None:
            raise ValueError("Unexpected EOF")
        if t[0] == "NUM":
            consume()
            return t[1]
        if t == ("OP", "("):
            consume()
            v = parse_add()
            consume(("OP", ")"))
            return v
        if t[0] == "ID":
            name = consume()[1]
            if peek() == ("OP", "("):
                consume()
                args = []
                if peek() != ("OP", ")"):
                    args.append(parse_add())
                    while peek() == ("OP", ","):
                        consume()
                        args.append(parse_add())
                consume(("OP", ")"))
                if name == "abs":
                    if len(args) != 1:
                        raise ValueError("abs takes 1 arg")
                    return abs(args[0])
                if name == "min":
                    if len(args) < 2:
                        raise ValueError("min takes >=2 args")
                    return min(args)
                if name == "max":
                    if len(args) < 2:
                        raise ValueError("max takes >=2 args")
                    return max(args)
                if name == "round":
                    if len(args) == 1:
                        return round(args[0])
                    if len(args) == 2:
                        return round(args[0], args[1])
                    raise ValueError("round takes 1 or 2 args")
                raise ValueError(f"Unknown function: {name}")
            if name not in env:
                raise ValueError(f"Unknown variable: {name}")
            return env[name]
        raise ValueError(f"Unexpected token: {t}")

    res = parse_add()
    if idx != len(toks):
        raise ValueError(f"Trailing token: {toks[idx]}")
    return res
''',
    "glob_match": r'''
from functools import lru_cache

def _compile_seg(pat: str):
    tokens = []
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*":
            if not tokens or tokens[-1] != ("STAR", None):
                tokens.append(("STAR", None))
            i += 1
        elif ch == "?":
            tokens.append(("ANY", None))
            i += 1
        elif ch == "\\":
            if i + 1 < n:
                tokens.append(("LIT", pat[i + 1]))
                i += 2
            else:
                tokens.append(("LIT", "\\"))
                i += 1
        elif ch == "[":
            j = i + 1
            neg = False
            if j < n and pat[j] in ("!", "^"):
                neg = True
                j += 1
            items = []
            closed = False
            while j < n:
                c = pat[j]
                if c == "]" and (items or j > i + 1 + (1 if neg else 0)):
                    closed = True
                    j += 1
                    break
                if c == "\\" and j + 1 < n:
                    c = pat[j + 1]
                    j += 2
                else:
                    j += 1
                if j + 1 < n and pat[j] == "-" and pat[j + 1] != "]":
                    j += 1
                    if pat[j] == "\\" and j + 1 < n:
                        end_c = pat[j + 1]
                        j += 2
                    else:
                        end_c = pat[j]
                        j += 1
                    items.append((c, end_c))
                else:
                    items.append((c, c))
            if closed:
                tokens.append(("CLS", (neg, tuple(items))))
                i = j
            else:
                tokens.append(("LIT", "["))
                i += 1
        else:
            tokens.append(("LIT", ch))
            i += 1
    return tuple(tokens)

def _match_seg(pat: str, text: str) -> bool:
    tokens = _compile_seg(pat)
    m, n = len(tokens), len(text)
    dp = [False] * (n + 1)
    dp[0] = True
    for kind, val in tokens:
        ndp = [False] * (n + 1)
        if kind == "STAR":
            seen = False
            for j in range(n + 1):
                if dp[j]:
                    seen = True
                if seen:
                    ndp[j] = True
        else:
            for j in range(n):
                if not dp[j]:
                    continue
                ch = text[j]
                if kind == "ANY":
                    ok = True
                elif kind == "LIT":
                    ok = ch == val
                else:
                    neg, ranges = val
                    hit = any(lo <= ch <= hi for lo, hi in ranges)
                    ok = (not hit) if neg else hit
                if ok:
                    ndp[j + 1] = True
        dp = ndp
    return dp[n]

def glob_match(pattern: str, path: str) -> bool:
    if pattern == "**":
        return True
    p_segs = pattern.split("/")
    t_segs = path.split("/")

    @lru_cache(maxsize=None)
    def match(pi: int, ti: int) -> bool:
        if pi == len(p_segs):
            return ti == len(t_segs)
        if p_segs[pi] == "**":
            if match(pi + 1, ti):
                return True
            if ti < len(t_segs) and match(pi, ti + 1):
                return True
            return False
        if ti == len(t_segs):
            return False
        return _match_seg(p_segs[pi], t_segs[ti]) and match(pi + 1, ti + 1)

    return match(0, 0)
''',
    "cron_next": r'''
import calendar
from datetime import datetime, timedelta

def _parse_field(raw: str, lo: int, hi: int, is_dow: bool = False) -> set[int]:
    if not raw:
        raise ValueError("Empty cron field")
    vals = set()
    for part in raw.split(","):
        if not part:
            raise ValueError(f"Empty item in {raw!r}")
        step = 1
        if "/" in part:
            pieces = part.split("/")
            if len(pieces) != 2 or not pieces[1].isdigit():
                raise ValueError(f"Invalid step in {part!r}")
            part, step = pieces[0], int(pieces[1])
            if step <= 0:
                raise ValueError("Step must be >= 1")
            has_step = True
        else:
            has_step = False
        if part == "*":
            a, b = lo, hi
        elif "-" in part:
            ab = part.split("-")
            if len(ab) != 2 or not ab[0].isdigit() or not ab[1].isdigit():
                raise ValueError(f"Invalid range {part!r}")
            a, b = int(ab[0]), int(ab[1])
            if a < lo or b > hi or a > b:
                raise ValueError(f"Out of range {part!r}")
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid value {part!r}")
            a = int(part)
            if a < lo or a > hi:
                raise ValueError(f"Out of range {part!r}")
            b = hi if has_step else a
        for v in range(a, b + 1, step):
            vals.add(0 if (is_dow and v == 7) else v)
    return vals

def next_cron(expr: str, after: datetime) -> datetime:
    fields = expr.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Expected 5 fields, got {len(fields)}")
    mins = sorted(_parse_field(fields[0], 0, 59))
    hours = sorted(_parse_field(fields[1], 0, 23))
    doms = _parse_field(fields[2], 1, 31)
    months = sorted(_parse_field(fields[3], 1, 12))
    dows = _parse_field(fields[4], 0, 7, is_dow=True)
    dom_restricted = fields[2] != "*"
    dow_restricted = fields[4] != "*"

    cur = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    end_year = after.year + 4

    def day_ok(y: int, m: int, d: int) -> bool:
        py_wd = datetime(y, m, d).weekday()  # Mon=0..Sun=6
        cron_wd = (py_wd + 1) % 7            # Sun=0..Sat=6
        m_dom = d in doms
        m_dow = cron_wd in dows
        if dom_restricted and dow_restricted:
            return m_dom or m_dow
        return m_dom and m_dow

    while cur.year <= end_year:
        if cur.month not in months:
            nxt_m = next((m for m in months if m > cur.month), None)
            if nxt_m is None:
                cur = cur.replace(year=cur.year + 1, month=months[0], day=1, hour=hours[0], minute=mins[0])
            else:
                cur = cur.replace(month=nxt_m, day=1, hour=hours[0], minute=mins[0])
            continue
        dim = calendar.monthrange(cur.year, cur.month)[1]
        if cur.day > dim or not day_ok(cur.year, cur.month, cur.day):
            if cur.day < dim:
                cur = cur.replace(day=cur.day + 1, hour=hours[0], minute=mins[0])
            else:
                cur = cur.replace(day=1, hour=hours[0], minute=mins[0]) + timedelta(days=dim)
            continue
        if cur.hour not in hours:
            nxt_h = next((h for h in hours if h > cur.hour), None)
            if nxt_h is None:
                cur = (cur.replace(hour=0, minute=0) + timedelta(days=1)).replace(hour=hours[0], minute=mins[0])
            else:
                cur = cur.replace(hour=nxt_h, minute=mins[0])
            continue
        if cur.minute not in mins:
            nxt_min = next((mi for mi in mins if mi > cur.minute), None)
            if nxt_min is None:
                cur = cur.replace(minute=0) + timedelta(hours=1)
            else:
                cur = cur.replace(minute=nxt_min)
            continue
        return cur
    raise ValueError("No matching cron time within 4 years")
''',
    "topo_kahn_priority": r'''
import heapq

def schedule_tasks(tasks, deps, k: int):
    if k < 1:
        raise ValueError("k must be >= 1")
    info = {}
    for tid, dur, prio in tasks:
        if tid in info:
            raise ValueError(f"Duplicate task {tid}")
        if dur < 0:
            raise ValueError(f"Negative duration {tid}")
        info[tid] = (dur, prio)
    if not info:
        if deps:
            raise ValueError("Unknown task in deps")
        return (0, {})
    adj = {tid: [] for tid in info}
    indeg = {tid: 0 for tid in info}
    seen_edges = set()
    for u, v in deps:
        if u not in info or v not in info:
            raise ValueError(f"Unknown task in dep ({u}, {v})")
        if u == v:
            raise ValueError(f"Self-loop {u}")
        if (u, v) in seen_edges:
            continue
        seen_edges.add((u, v))
        adj[u].append(v)
        indeg[v] += 1

    ready = [(-info[tid][1], tid) for tid, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    running = []  # (end_time, tid)
    start_times = {}
    free = k
    t = 0
    done = 0
    makespan = 0

    def finish(tid, now):
        nonlocal done, makespan
        done += 1
        end_t = start_times[tid] + info[tid][0]
        if end_t > makespan:
            makespan = end_t
        for nxt in adj[tid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(ready, (-info[nxt][1], nxt))

    while done < len(info):
        while running and running[0][0] == t:
            _, tid = heapq.heappop(running)
            free += 1
            finish(tid, t)
        while ready and free > 0:
            _, tid = heapq.heappop(ready)
            start_times[tid] = t
            dur = info[tid][0]
            if dur == 0:
                finish(tid, t)
            else:
                free -= 1
                heapq.heappush(running, (t + dur, tid))
        if done < len(info):
            if not running:
                raise ValueError("Cycle detected")
            t = running[0][0]

    return (makespan, start_times)
''',
}
