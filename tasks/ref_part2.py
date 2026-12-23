from __future__ import annotations

REF_PART2: dict[str, str] = {
    "spreadsheet_eval": r'''
import re

_TOK_RE = re.compile(
    r"\s*(?:(\d+\.\d*|\.\d+|\d+)"
    r"|(<=|>=|!=|[+\-*/(),:=<>])"
    r"|([A-Za-z_][A-Za-z0-9_]*))"
)
_CELL_RE = re.compile(r"^([A-Za-z])([1-9][0-9]?)$")

def _tokenize(s: str):
    pos = 0
    out = []
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _TOK_RE.match(s, pos)
        if not m:
            raise ValueError(f"Bad char at {pos}: {s[pos:]!r}")
        num, op, ident = m.groups()
        if num is not None:
            out.append(("NUM", float(num)))
        elif op is not None:
            out.append(("OP", op))
        else:
            out.append(("ID", ident.upper()))
        pos = m.end()
    return out

def _split_top_args(toks):
    if not toks:
        return []
    args = []
    depth = 0
    cur = []
    for t in toks:
        if t == ("OP", "("):
            depth += 1
        elif t == ("OP", ")"):
            depth -= 1
        elif t == ("OP", ",") and depth == 0:
            args.append(cur)
            cur = []
            continue
        cur.append(t)
    args.append(cur)
    return args

def eval_sheet(cells: dict):
    norm = {k.upper(): v for k, v in cells.items()}
    memo = {}
    visiting = set()

    def get_cell(ref: str, allow_str: bool = False):
        ref = ref.upper()
        if ref not in norm:
            return 0.0
        if ref in memo:
            val = memo[ref]
        else:
            if ref in visiting:
                raise ValueError(f"Cycle at {ref}")
            visiting.add(ref)
            raw = norm[ref]
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                val = float(raw)
            elif isinstance(raw, str):
                if raw.startswith("="):
                    val = eval_formula(raw[1:])
                else:
                    val = raw
            else:
                raise ValueError(f"Unsupported value at {ref}")
            visiting.remove(ref)
            memo[ref] = val
        if isinstance(val, str) and not allow_str:
            raise ValueError(f"String cell in arithmetic: {ref}")
        return val

    def eval_tokens(toks, allow_cmp=False) -> float:
        idx = 0

        def peek():
            return toks[idx] if idx < len(toks) else None

        def consume(exp=None):
            nonlocal idx
            t = peek()
            if t is None or (exp is not None and t != exp):
                raise ValueError(f"Expected {exp}, got {t}")
            idx += 1
            return t

        def parse_cmp():
            left = parse_add()
            if allow_cmp and (t := peek()) is not None and t[0] == "OP" and t[1] in ("=", "!=", "<", "<=", ">", ">="):
                op = consume()[1]
                right = parse_add()
                if op == "=":
                    return 1.0 if left == right else 0.0
                if op == "!=":
                    return 1.0 if left != right else 0.0
                if op == "<":
                    return 1.0 if left < right else 0.0
                if op == "<=":
                    return 1.0 if left <= right else 0.0
                if op == ">":
                    return 1.0 if left > right else 0.0
                return 1.0 if left >= right else 0.0
            return left

        def parse_add():
            v = parse_mul()
            while (t := peek()) in (("OP", "+"), ("OP", "-")):
                consume()
                r = parse_mul()
                v = v + r if t[1] == "+" else v - r
            return v

        def parse_mul():
            v = parse_unary()
            while (t := peek()) in (("OP", "*"), ("OP", "/")):
                consume()
                r = parse_unary()
                if t[1] == "*":
                    v *= r
                else:
                    if r == 0:
                        raise ValueError("Division by zero")
                    v /= r
            return v

        def parse_unary():
            if peek() == ("OP", "+"):
                consume()
                return +parse_unary()
            if peek() == ("OP", "-"):
                consume()
                return -parse_unary()
            return parse_atom()

        def parse_atom():
            nonlocal idx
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
                    depth = 1
                    inner = []
                    while depth > 0:
                        nt = consume()
                        if nt == ("OP", "("):
                            depth += 1
                            inner.append(nt)
                        elif nt == ("OP", ")"):
                            depth -= 1
                            if depth > 0:
                                inner.append(nt)
                        else:
                            inner.append(nt)
                    arg_toks = _split_top_args(inner)
                    if name == "IF":
                        if len(arg_toks) != 3:
                            raise ValueError("IF takes 3 args")
                        cond = eval_tokens(arg_toks[0], allow_cmp=True)
                        return eval_tokens(arg_toks[1] if cond != 0 else arg_toks[2])
                    if name in ("SUM", "AVG", "MIN", "MAX"):
                        vals = []
                        for at in arg_toks:
                            if len(at) == 3 and at[0][0] == "ID" and at[1] == ("OP", ":") and at[2][0] == "ID":
                                m1 = _CELL_RE.match(at[0][1])
                                m2 = _CELL_RE.match(at[2][1])
                                if not m1 or not m2:
                                    raise ValueError("Invalid range")
                                c1, r1 = ord(m1.group(1)), int(m1.group(2))
                                c2, r2 = ord(m2.group(1)), int(m2.group(2))
                                for cc in range(min(c1, c2), max(c1, c2) + 1):
                                    for rr in range(min(r1, r2), max(r1, r2) + 1):
                                        cname = f"{chr(cc)}{rr}"
                                        if cname in norm:
                                            cv = get_cell(cname, allow_str=True)
                                            if isinstance(cv, (int, float)):
                                                vals.append(float(cv))
                            else:
                                vals.append(eval_tokens(at))
                        if name == "SUM":
                            return float(sum(vals))
                        if not vals:
                            raise ValueError(f"{name} on empty values")
                        if name == "AVG":
                            return sum(vals) / len(vals)
                        if name == "MIN":
                            return min(vals)
                        return max(vals)
                    raise ValueError(f"Unknown function: {name}")
                if not _CELL_RE.match(name):
                    raise ValueError(f"Invalid cell ref: {name}")
                return float(get_cell(name, allow_str=False))
            raise ValueError(f"Unexpected token: {t}")

        res = parse_cmp()
        if idx != len(toks):
            raise ValueError(f"Trailing token: {toks[idx]}")
        return float(res)

    def eval_formula(body: str) -> float:
        toks = _tokenize(body)
        if not toks:
            raise ValueError("Empty formula")
        return eval_tokens(toks, allow_cmp=False)

    return {k: get_cell(k, allow_str=True) for k in cells}
''',
    "token_bucket_sim": r'''
import math

def simulate_rate_limiter(global_capacity, global_refill_rate, user_capacity, user_refill_rate, requests):
    if global_capacity <= 0 or user_capacity <= 0:
        raise ValueError("capacities must be > 0")
    if global_refill_rate < 0 or user_refill_rate < 0:
        raise ValueError("refill rates must be >= 0")
    g_tok = float(global_capacity)
    g_last = None
    users = {}
    prev_t = None
    out = []
    eps = 1e-12
    for req_id, user_id, t, cost in requests:
        t = float(t)
        cost = float(cost)
        if cost < 0:
            raise ValueError("cost must be >= 0")
        if prev_t is not None and t < prev_t:
            raise ValueError("timestamps must be non-decreasing")
        prev_t = t
        if g_last is None:
            g_last = t
        else:
            g_tok = min(float(global_capacity), g_tok + (t - g_last) * global_refill_rate)
            g_last = t
        if user_id not in users:
            u_tok, u_last = float(user_capacity), t
        else:
            u_tok, u_last = users[user_id]
            u_tok = min(float(user_capacity), u_tok + (t - u_last) * user_refill_rate)
            u_last = t
        if cost <= g_tok + eps and cost <= u_tok + eps:
            g_tok = max(0.0, g_tok - cost)
            u_tok = max(0.0, u_tok - cost)
            users[user_id] = (u_tok, u_last)
            out.append((req_id, True, 0.0))
        else:
            users[user_id] = (u_tok, u_last)
            def wait_for(need, cap, rate):
                if need <= eps:
                    return 0.0
                if cost > cap + eps or rate == 0:
                    return math.inf
                return need / rate
            w = max(
                wait_for(cost - g_tok, global_capacity, global_refill_rate),
                wait_for(cost - u_tok, user_capacity, user_refill_rate),
            )
            out.append((req_id, False, w))
    return out
''',
    "myers_diff_patch": r'''
def diff_lines(old: list[str], new: list[str]):
    m, n = len(old), len(new)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        oi = old[i]
        row = dp[i]
        nrow = dp[i + 1]
        for j in range(n - 1, -1, -1):
            if oi == new[j]:
                row[j] = nrow[j + 1] + 1
            else:
                a = nrow[j]
                b = row[j + 1]
                row[j] = a if a >= b else b
    raw = []
    i = j = 0
    while i < m and j < n:
        if old[i] == new[j]:
            raw.append(("equal", old[i]))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            raw.append(("delete", old[i]))
            i += 1
        else:
            raw.append(("insert", new[j]))
            j += 1
    while i < m:
        raw.append(("delete", old[i]))
        i += 1
    while j < n:
        raw.append(("insert", new[j]))
        j += 1
    ops = []
    k = 0
    while k < len(raw):
        if raw[k][0] == "equal":
            buf = []
            while k < len(raw) and raw[k][0] == "equal":
                buf.append(raw[k][1])
                k += 1
            ops.append(("equal", buf))
        else:
            dels, ins = [], []
            while k < len(raw) and raw[k][0] != "equal":
                if raw[k][0] == "delete":
                    dels.append(raw[k][1])
                else:
                    ins.append(raw[k][1])
                k += 1
            if dels:
                ops.append(("delete", dels))
            if ins:
                ops.append(("insert", ins))
    return ops

def apply_patch(old: list[str], ops):
    out = []
    idx = 0
    for tag, lines in ops:
        if tag == "equal":
            if old[idx:idx + len(lines)] != lines:
                raise ValueError("Equal mismatch")
            out.extend(lines)
            idx += len(lines)
        elif tag == "delete":
            if old[idx:idx + len(lines)] != lines:
                raise ValueError("Delete mismatch")
            idx += len(lines)
        elif tag == "insert":
            out.extend(lines)
        else:
            raise ValueError(f"Unknown op {tag}")
    if idx != len(old):
        raise ValueError("Old not fully consumed")
    return out

def _hunks(base, target):
    ops = diff_lines(base, target)
    hunks = []  # (b0, b1, replacement_lines)
    bi = 0
    k = 0
    while k < len(ops):
        tag, lines = ops[k]
        if tag == "equal":
            bi += len(lines)
            k += 1
        else:
            b0 = bi
            rep = []
            while k < len(ops) and ops[k][0] != "equal":
                if ops[k][0] == "delete":
                    bi += len(ops[k][1])
                else:
                    rep.extend(ops[k][1])
                k += 1
            hunks.append((b0, bi, rep))
    return hunks

def _apply_hunks(base, b0, b1, hs):
    out = []
    cur = b0
    for s, e, rep in hs:
        out.extend(base[cur:s])
        out.extend(rep)
        cur = e
    out.extend(base[cur:b1])
    return out

def three_way_merge(base, ours, theirs):
    oh = _hunks(base, ours)
    th = _hunks(base, theirs)
    events = [(s, e, "o", rep) for s, e, rep in oh] + [(s, e, "t", rep) for s, e, rep in th]
    events.sort(key=lambda x: (x[0], x[1]))
    merged = []
    conflict = False
    cur = 0
    i = 0
    while i < len(events):
        s0, e0, side0, rep0 = events[i]
        o_list = [(s0, e0, rep0)] if side0 == "o" else []
        t_list = [(s0, e0, rep0)] if side0 == "t" else []
        i += 1
        while i < len(events):
            s1, e1, side1, rep1 = events[i]
            # Overlap: non-empty strictly overlapping, or both empty at same point, or empty inside/at edge of non-empty
            if (s1 < e0) or (s1 == e0 and (s0 == e0 or s1 == e1)):
                if side1 == "o":
                    o_list.append((s1, e1, rep1))
                else:
                    t_list.append((s1, e1, rep1))
                if e1 > e0:
                    e0 = e1
                i += 1
            else:
                break
        merged.extend(base[cur:s0])
        if o_list and not t_list:
            merged.extend(_apply_hunks(base, s0, e0, o_list))
        elif t_list and not o_list:
            merged.extend(_apply_hunks(base, s0, e0, t_list))
        else:
            oc = _apply_hunks(base, s0, e0, o_list)
            tc = _apply_hunks(base, s0, e0, t_list)
            if oc == tc:
                merged.extend(oc)
            else:
                conflict = True
                merged.extend(["<<<<<<< OURS", *oc, "=======", *tc, ">>>>>>> THEIRS"])
        cur = e0
    merged.extend(base[cur:])
    return (merged, conflict)
''',
    "json_patch_rfc6902": r'''
import copy

def _parse_ptr(ptr: str) -> list[str]:
    if not isinstance(ptr, str):
        raise ValueError("Pointer must be str")
    if ptr == "":
        return []
    if not ptr.startswith("/"):
        raise ValueError(f"Pointer must start with '/': {ptr!r}")
    out = []
    for seg in ptr.split("/")[1:]:
        out.append(seg.replace("~1", "/").replace("~0", "~"))
    return out

def _arr_idx(tok: str, length: int, allow_end: bool) -> int:
    if tok == "-":
        if allow_end:
            return length
        raise ValueError("'-' not allowed here")
    if not tok.isdigit() or (len(tok) > 1 and tok[0] == "0"):
        raise ValueError(f"Invalid array index: {tok!r}")
    idx = int(tok)
    if allow_end:
        if idx > length:
            raise ValueError("Index out of bounds")
    else:
        if idx >= length:
            raise ValueError("Index out of bounds")
    return idx

def _resolve_parent(doc, tokens: list[str]):
    cur = doc
    for tok in tokens[:-1]:
        if isinstance(cur, dict):
            if tok not in cur:
                raise ValueError(f"Missing key: {tok}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_arr_idx(tok, len(cur), False)]
        else:
            raise ValueError("Cannot traverse scalar")
    return cur, tokens[-1]

def _get(doc, tokens: list[str]):
    if not tokens:
        return doc
    parent, key = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise ValueError(f"Missing key: {key}")
        return parent[key]
    if isinstance(parent, list):
        return parent[_arr_idx(key, len(parent), False)]
    raise ValueError("Cannot traverse scalar")

def _add(doc, tokens: list[str], value):
    if not tokens:
        return copy.deepcopy(value)
    parent, key = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        parent[key] = copy.deepcopy(value)
    elif isinstance(parent, list):
        idx = _arr_idx(key, len(parent), True)
        parent.insert(idx, copy.deepcopy(value))
    else:
        raise ValueError("Cannot add to scalar")
    return doc

def _remove(doc, tokens: list[str]):
    if not tokens:
        raise ValueError("Cannot remove root")
    parent, key = _resolve_parent(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise ValueError(f"Missing key: {key}")
        val = parent.pop(key)
    elif isinstance(parent, list):
        idx = _arr_idx(key, len(parent), False)
        val = parent.pop(idx)
    else:
        raise ValueError("Cannot remove from scalar")
    return doc, val

def _json_eq(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_eq(x, y) for x, y in zip(a, b))
    return a == b

def apply_json_patch(doc, patch: list[dict]):
    cur = copy.deepcopy(doc)
    for item in patch:
        if not isinstance(item, dict) or "op" not in item or "path" not in item:
            raise ValueError("Invalid patch entry")
        op = item["op"]
        path_toks = _parse_ptr(item["path"])
        if op == "add":
            if "value" not in item:
                raise ValueError("Missing value")
            cur = _add(cur, path_toks, item["value"])
        elif op == "remove":
            cur, _ = _remove(cur, path_toks)
        elif op == "replace":
            if "value" not in item:
                raise ValueError("Missing value")
            if not path_toks:
                cur = copy.deepcopy(item["value"])
            else:
                parent, key = _resolve_parent(cur, path_toks)
                if isinstance(parent, dict):
                    if key not in parent:
                        raise ValueError("Missing key")
                    parent[key] = copy.deepcopy(item["value"])
                elif isinstance(parent, list):
                    idx = _arr_idx(key, len(parent), False)
                    parent[idx] = copy.deepcopy(item["value"])
                else:
                    raise ValueError("Cannot replace on scalar")
        elif op == "move":
            if "from" not in item:
                raise ValueError("Missing from")
            from_toks = _parse_ptr(item["from"])
            if len(path_toks) > len(from_toks) and path_toks[:len(from_toks)] == from_toks:
                raise ValueError("Cannot move into proper descendant")
            if from_toks == path_toks:
                _get(cur, from_toks)
            else:
                cur, val = _remove(cur, from_toks)
                cur = _add(cur, path_toks, val)
        elif op == "copy":
            if "from" not in item:
                raise ValueError("Missing from")
            from_toks = _parse_ptr(item["from"])
            val = _get(cur, from_toks)
            cur = _add(cur, path_toks, val)
        elif op == "test":
            if "value" not in item:
                raise ValueError("Missing value")
            val = _get(cur, path_toks)
            if not _json_eq(val, item["value"]):
                raise ValueError("Test failed")
        else:
            raise ValueError(f"Unknown op: {op}")
    return cur
''',
    "regex_engine": r'''
class _State:
    __slots__ = ("pred", "eps")
    def __init__(self, pred=None):
        self.pred = pred  # (callable, next_state) or None
        self.eps = []

def _shorthand(ch):
    if ch == "d":
        return lambda c: "0" <= c <= "9"
    if ch == "w":
        return lambda c: c.isalnum() and c.isascii() or c == "_"
    if ch == "s":
        return lambda c: c in " \t\n\r\f\v"
    return None

def _parse_regex(pat: str):
    n = len(pat)
    i = 0

    def parse_alt():
        nonlocal i
        parts = [parse_concat()]
        while i < n and pat[i] == "|":
            i += 1
            parts.append(parse_concat())
        if len(parts) == 1:
            return parts[0]
        return ("ALT", parts)

    def parse_concat():
        nonlocal i
        items = []
        while i < n and pat[i] not in "|)":
            items.append(parse_quant())
        if not items:
            return ("EMPTY",)
        if len(items) == 1:
            return items[0]
        return ("SEQ", items)

    def parse_quant():
        nonlocal i
        atom = parse_atom()
        if i < n and pat[i] in "*+?":
            q = pat[i]
            i += 1
            if i < n and pat[i] in "*+?":
                raise ValueError("Invalid repeated quantifier")
            return ("Q", q, atom)
        return atom

    def parse_class():
        nonlocal i
        i += 1  # skip '['
        if i >= n:
            raise ValueError("Unclosed '['")
        neg = False
        if pat[i] == "^":
            neg = True
            i += 1
        preds = []
        first = True
        while i < n:
            ch = pat[i]
            if ch == "]" and not first:
                i += 1
                if neg:
                    return ("PRED", lambda c, ps=tuple(preds): not any(p(c) for p in ps))
                return ("PRED", lambda c, ps=tuple(preds): any(p(c) for p in ps))
            first = False
            if ch == "\\":
                if i + 1 >= n:
                    raise ValueError("Trailing backslash")
                esc = pat[i + 1]
                i += 2
                sh = _shorthand(esc)
                if sh is not None:
                    preds.append(sh)
                    continue
                lo = esc
            else:
                lo = ch
                i += 1
            if i + 1 < n and pat[i] == "-" and pat[i + 1] != "]":
                i += 1
                if pat[i] == "\\":
                    if i + 1 >= n:
                        raise ValueError("Trailing backslash")
                    hi = pat[i + 1]
                    i += 2
                else:
                    hi = pat[i]
                    i += 1
                preds.append(lambda c, a=lo, b=hi: a <= c <= b)
            else:
                preds.append(lambda c, a=lo: c == a)
        raise ValueError("Unclosed '['")

    def parse_atom():
        nonlocal i
        if i >= n:
            raise ValueError("Unexpected end")
        ch = pat[i]
        if ch in "*+?":
            raise ValueError(f"Dangling quantifier: {ch}")
        if ch == ")":
            raise ValueError("Unmatched ')'")
        if ch == "(":
            i += 1
            node = parse_alt()
            if i >= n or pat[i] != ")":
                raise ValueError("Unclosed '('")
            i += 1
            return node
        if ch == "[":
            return parse_class()
        if ch == ".":
            i += 1
            return ("PRED", lambda c: c != "\n")
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError("Trailing backslash")
            esc = pat[i + 1]
            i += 2
            sh = _shorthand(esc)
            if sh is not None:
                return ("PRED", sh)
            return ("PRED", lambda c, a=esc: c == a)
        i += 1
        return ("PRED", lambda c, a=ch: c == a)

    tree = parse_alt()
    if i != n:
        raise ValueError("Unmatched ')'")
    return tree

def _compile_nfa(node):
    kind = node[0]
    if kind == "EMPTY":
        s = _State()
        return s, s
    if kind == "PRED":
        s, e = _State(), _State()
        s.pred = (node[1], e)
        return s, e
    if kind == "SEQ":
        s, e = _compile_nfa(node[1][0])
        for sub in node[1][1:]:
            s2, e2 = _compile_nfa(sub)
            e.eps.append(s2)
            e = e2
        return s, e
    if kind == "ALT":
        s, e = _State(), _State()
        for sub in node[1]:
            s2, e2 = _compile_nfa(sub)
            s.eps.append(s2)
            e2.eps.append(e)
        return s, e
    if kind == "Q":
        _, q, sub = node
        s2, e2 = _compile_nfa(sub)
        if q == "?":
            s, e = _State(), _State()
            s.eps.extend((s2, e))
            e2.eps.append(e)
            return s, e
        if q == "*":
            s, e = _State(), _State()
            s.eps.extend((s2, e))
            e2.eps.extend((s2, e))
            return s, e
        s, e = _State(), _State()
        s.eps.append(s2)
        e2.eps.extend((s2, e))
        return s, e
    raise ValueError(kind)

def _closure(states):
    seen = set(states)
    stack = list(states)
    while stack:
        st = stack.pop()
        for nxt in st.eps:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen

def regex_fullmatch(pattern: str, text: str) -> bool:
    start, accept = _compile_nfa(_parse_regex(pattern))
    cur = _closure([start])
    for ch in text:
        nxt = []
        for st in cur:
            if st.pred is not None and st.pred[0](ch):
                nxt.append(st.pred[1])
        cur = _closure(nxt)
        if not cur:
            return False
    return accept in cur

def regex_search(pattern: str, text: str):
    start, accept = _compile_nfa(_parse_regex(pattern))
    n = len(text)
    for i in range(n + 1):
        cur = _closure([start])
        best = i if accept in cur else None
        for j in range(i, n):
            ch = text[j]
            nxt = []
            for st in cur:
                if st.pred is not None and st.pred[0](ch):
                    nxt.append(st.pred[1])
            cur = _closure(nxt)
            if not cur:
                break
            if accept in cur:
                best = j + 1
        if best is not None:
            return (i, best)
    return None
''',
    "bit_pack_varint": r'''
import heapq
import struct

_MAGIC = b"CH"

def _code_lengths(data: bytes) -> dict[int, int]:
    freq = {}
    for b in data:
        freq[b] = freq.get(b, 0) + 1
    if not freq:
        return {}
    if len(freq) == 1:
        sym = next(iter(freq))
        return {sym: 1}
    heap = [(cnt, sym, sym) for sym, cnt in sorted(freq.items())]
    heapq.heapify(heap)
    while len(heap) > 1:
        c1, k1, n1 = heapq.heappop(heap)
        c2, k2, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (c1 + c2, min(k1, k2), (n1, n2)))
    lengths = {}
    def walk(node, depth):
        if isinstance(node, int):
            lengths[node] = depth
        else:
            walk(node[0], depth + 1)
            walk(node[1], depth + 1)
    walk(heap[0][2], 0)
    return lengths

def _canonical_codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    items = sorted(lengths.items(), key=lambda x: (x[1], x[0]))
    code = 0
    prev_len = 0
    codes = {}
    for sym, ln in items:
        code <<= (ln - prev_len)
        codes[sym] = (code, ln)
        code += 1
        prev_len = ln
    return codes

def huffman_encode(data: bytes) -> bytes:
    n = len(data)
    lengths = _code_lengths(data)
    items = sorted(lengths.items())
    out = bytearray(_MAGIC)
    out += struct.pack(">IH", n, len(items))
    for sym, ln in items:
        out.append(sym)
        out.append(ln)
    if n == 0:
        return bytes(out)
    codes = _canonical_codes(lengths)
    buf = 0
    nbits = 0
    for b in data:
        c, ln = codes[b]
        buf = (buf << ln) | c
        nbits += ln
        while nbits >= 8:
            nbits -= 8
            out.append((buf >> nbits) & 0xFF)
            buf &= (1 << nbits) - 1 if nbits else 0
    if nbits > 0:
        out.append((buf << (8 - nbits)) & 0xFF)
    return bytes(out)

def huffman_decode(blob: bytes) -> bytes:
    if len(blob) < 8 or blob[:2] != _MAGIC:
        raise ValueError("Invalid header")
    n, k = struct.unpack(">IH", blob[2:8])
    pos = 8
    if len(blob) < pos + 2 * k:
        raise ValueError("Truncated codebook")
    lengths = {}
    for _ in range(k):
        sym = blob[pos]
        ln = blob[pos + 1]
        pos += 2
        if sym in lengths or ln == 0 or ln > 64:
            raise ValueError("Invalid code length")
        lengths[sym] = ln
    if n == 0:
        if k != 0 or pos != len(blob):
            raise ValueError("Trailing data for empty payload")
        return b""
    if k == 0:
        raise ValueError("Missing codebook")
    # Kraft inequality check
    max_len = max(lengths.values())
    kraft = sum(1 << (max_len - ln) for ln in lengths.values())
    if k > 1 and kraft != (1 << max_len):
        raise ValueError("Invalid Huffman tree")
    if k == 1 and kraft > (1 << max_len):
        raise ValueError("Invalid single-symbol Huffman tree")
    codes = _canonical_codes(lengths)
    # Build decode trie
    root = {}
    for sym, (c, ln) in codes.items():
        node = root
        for shift in range(ln - 1, -1, -1):
            bit = (c >> shift) & 1
            node = node.setdefault(bit, {})
        node["sym"] = sym
    out = bytearray()
    node = root
    bit_pos = pos * 8
    total_bits = len(blob) * 8
    while len(out) < n:
        if bit_pos >= total_bits:
            raise ValueError("Truncated bitstream")
        byte_val = blob[bit_pos >> 3]
        bit = (byte_val >> (7 - (bit_pos & 7))) & 1
        bit_pos += 1
        if bit not in node:
            raise ValueError("Undecodable bit sequence")
        node = node[bit]
        if "sym" in node:
            out.append(node["sym"])
            node = root
    rem = (8 - (bit_pos & 7)) & 7
    if bit_pos + rem != total_bits:
        raise ValueError("Extra trailing bytes")
    if rem > 0:
        last_byte = blob[-1]
        mask = (1 << rem) - 1
        if last_byte & mask:
            raise ValueError("Non-zero padding bits")
    return bytes(out)
''',
    "min_cost_flow_assign": r'''
from collections import deque

def assign_workers(cost_matrix, worker_caps, job_demands, forbidden=None):
    forb = forbidden or set()
    W = len(worker_caps)
    J = len(job_demands)
    if len(cost_matrix) != W or any(len(row) != J for row in cost_matrix):
        raise ValueError("cost_matrix shape mismatch")
    if any(c < 0 for c in worker_caps) or any(d < 0 for d in job_demands):
        raise ValueError("negative cap/demand")
    need = sum(job_demands)
    if need == 0:
        return (0, {})
    if sum(worker_caps) < need:
        return None
    S = W + J
    T = S + 1
    N = T + 1
    graph = [[] for _ in range(N)]

    def add_edge(u, v, cap, cost):
        idx_u = len(graph[u])
        idx_v = len(graph[v])
        graph[u].append([v, cap, cost, idx_v])
        graph[v].append([u, 0, -cost, idx_u])
        return idx_u

    for w in range(W):
        if worker_caps[w] > 0:
            add_edge(S, w, worker_caps[w], 0)
    wj_edges = {}
    for w in range(W):
        for j in range(J):
            if (w, j) not in forb and worker_caps[w] > 0 and job_demands[j] > 0:
                cap = min(worker_caps[w], job_demands[j])
                wj_edges[(w, j)] = (add_edge(w, W + j, cap, cost_matrix[w][j]), cap)
    for j in range(J):
        if job_demands[j] > 0:
            add_edge(W + j, T, job_demands[j], 0)

    flow = 0
    total_cost = 0
    INF = 10**30
    while flow < need:
        dist = [INF] * N
        in_q = [False] * N
        parent = [None] * N
        dist[S] = 0
        q = deque([S])
        in_q[S] = True
        while q:
            u = q.popleft()
            in_q[u] = False
            for ei, (v, cap, cost, _) in enumerate(graph[u]):
                if cap > 0 and dist[u] + cost < dist[v]:
                    dist[v] = dist[u] + cost
                    parent[v] = (u, ei)
                    if not in_q[v]:
                        q.append(v)
                        in_q[v] = True
        if dist[T] == INF:
            return None
        add_f = need - flow
        v = T
        while v != S:
            u, ei = parent[v]
            add_f = min(add_f, graph[u][ei][1])
            v = u
        v = T
        while v != S:
            u, ei = parent[v]
            e = graph[u][ei]
            e[1] -= add_f
            graph[v][e[3]][1] += add_f
            v = u
        flow += add_f
        total_cost += add_f * dist[T]

    alloc = {}
    for (w, j), (ei, orig_cap) in wj_edges.items():
        used = orig_cap - graph[w][ei][1]
        if used > 0:
            alloc[(w, j)] = used
    return (total_cost, alloc)
''',
    "sql_mini_engine": r'''
import re
from collections import defaultdict
from functools import cmp_to_key

_KEYWORDS = {
    "SELECT", "FROM", "INNER", "LEFT", "JOIN", "ON", "WHERE", "GROUP", "BY",
    "HAVING", "ORDER", "ASC", "DESC", "LIMIT", "OFFSET", "AS", "AND", "OR",
    "NOT", "IS", "NULL", "IN", "TRUE", "FALSE", "COUNT", "SUM", "AVG", "MIN", "MAX",
}

def _tokenize(sql: str):
    toks = []
    i = 0
    n = len(sql)
    while i < n:
        c = sql[i]
        if c.isspace():
            i += 1
            continue
        if c == "'":
            i += 1
            buf = []
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        buf.append("'")
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    buf.append(sql[i])
                    i += 1
            else:
                raise ValueError("Unclosed string")
            toks.append(("STR", "".join(buf)))
            continue
        if sql[i:i+2] in ("!=", "<=", ">="):
            toks.append(("OP", sql[i:i+2]))
            i += 2
            continue
        if c in "(),.*=<>+;":
            if c != ";":
                toks.append(("OP", c))
            i += 1
            continue
        if c.isdigit() or (c == "-" and i + 1 < n and sql[i+1].isdigit()):
            j = i + 1
            is_f = False
            while j < n and (sql[j].isdigit() or sql[j] == "."):
                if sql[j] == ".":
                    is_f = True
                j += 1
            toks.append(("NUM", float(sql[i:j]) if is_f else int(sql[i:j])))
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            word = sql[i:j]
            if word.upper() in _KEYWORDS:
                toks.append(("KW", word.upper(), word))
            else:
                toks.append(("ID", word))
            i = j
            continue
        raise ValueError(f"Unexpected char: {c!r}")
    return toks

class _Parser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0
    def peek(self, off=0):
        j = self.i + off
        return self.toks[j] if j < len(self.toks) else None
    def is_kw(self, kw, off=0):
        t = self.peek(off)
        return t is not None and t[0] == "KW" and t[1] == kw
    def is_op(self, op, off=0):
        t = self.peek(off)
        return t is not None and t[0] == "OP" and t[1] == op
    def take_kw(self, kw):
        if not self.is_kw(kw):
            raise ValueError(f"Expected {kw}, got {self.peek()}")
        t = self.toks[self.i]; self.i += 1; return t
    def take_op(self, op):
        if not self.is_op(op):
            raise ValueError(f"Expected {op}, got {self.peek()}")
        t = self.toks[self.i]; self.i += 1; return t
    def take_ident(self):
        t = self.peek()
        if t is None or t[0] not in ("ID", "KW"):
            raise ValueError(f"Expected identifier, got {t}")
        self.i += 1
        return t[2] if t[0] == "KW" else t[1]
    def take_colref(self):
        a = self.take_ident()
        if self.is_op("."):
            self.take_op(".")
            b = self.take_ident()
            return ("COL", a, b)
        return ("COL", None, a)
    def take_val_expr(self):
        t = self.peek()
        if t is None:
            raise ValueError("Unexpected EOF")
        if t[0] in ("STR", "NUM"):
            self.i += 1; return ("LIT", t[1])
        if self.is_kw("NULL"):
            self.i += 1; return ("LIT", None)
        if self.is_kw("TRUE"):
            self.i += 1; return ("LIT", True)
        if self.is_kw("FALSE"):
            self.i += 1; return ("LIT", False)
        if t[0] == "KW" and t[1] in ("COUNT", "SUM", "AVG", "MIN", "MAX") and self.is_op("(", 1):
            fn = t[1]; self.i += 2
            if fn == "COUNT" and self.is_op("*"):
                self.take_op("*"); self.take_op(")")
                return ("AGG", "COUNT", None, "COUNT(*)")
            col = self.take_colref()
            self.take_op(")")
            raw = f"{fn}({col[1] + '.' if col[1] else ''}{col[2]})"
            return ("AGG", fn, col, raw)
        return self.take_colref()
    def parse_cond(self):
        return self.parse_or()
    def parse_or(self):
        left = self.parse_and()
        while self.is_kw("OR"):
            self.take_kw("OR")
            left = ("OR", left, self.parse_and())
        return left
    def parse_and(self):
        left = self.parse_not()
        while self.is_kw("AND"):
            self.take_kw("AND")
            left = ("AND", left, self.parse_not())
        return left
    def parse_not(self):
        if self.is_kw("NOT"):
            self.take_kw("NOT")
            return ("NOT", self.parse_not())
        return self.parse_pred()
    def parse_pred(self):
        if self.is_op("("):
            self.take_op("(")
            e = self.parse_cond()
            self.take_op(")")
            return e
        left = self.take_val_expr()
        if self.is_kw("IS"):
            self.take_kw("IS")
            neg = False
            if self.is_kw("NOT"):
                self.take_kw("NOT"); neg = True
            self.take_kw("NULL")
            return ("ISNULL", left, neg)
        if self.is_kw("IN"):
            self.take_kw("IN")
            self.take_op("(")
            items = [self.take_val_expr()]
            while self.is_op(","):
                self.take_op(",")
                items.append(self.take_val_expr())
            self.take_op(")")
            return ("IN", left, items)
        t = self.peek()
        if t and t[0] == "OP" and t[1] in ("=", "!=", "<", "<=", ">", ">="):
            op = t[1]; self.i += 1
            right = self.take_val_expr()
            return ("CMP", op, left, right)
        raise ValueError(f"Expected operator, got {t}")

def _has_agg(node) -> bool:
    if not isinstance(node, tuple):
        return False
    if node[0] == "AGG":
        return True
    return any(_has_agg(x) for x in node[1:])

def _resolve_col(row, aliases, tbl, col, proj=None):
    if tbl is not None:
        if tbl not in aliases:
            raise ValueError(f"Unknown table alias: {tbl}")
        r = row.get(tbl)
        if r is None:
            return None
        if col not in r:
            raise ValueError(f"Unknown column {tbl}.{col}")
        return r[col]
    if proj is not None and col in proj:
        return proj[col]
    found = [al for al in aliases if col in aliases[al]]
    if len(found) == 1:
        r = row.get(found[0])
        return None if r is None else r[col]
    if len(found) > 1:
        raise ValueError(f"Ambiguous column: {col}")
    raise ValueError(f"Unknown column: {col}")

def _eval_agg(fn, col_node, group_rows, aliases):
    if fn == "COUNT" and col_node is None:
        return len(group_rows)
    vals = []
    for r in group_rows:
        v = _resolve_col(r, aliases, col_node[1], col_node[2])
        if v is not None:
            vals.append(v)
    if fn == "COUNT":
        return len(vals)
    if not vals:
        return None
    if fn == "SUM":
        return sum(vals)
    if fn == "AVG":
        return sum(vals) / len(vals)
    if fn == "MIN":
        return min(vals)
    if fn == "MAX":
        return max(vals)
    raise ValueError(fn)

def _eval_val(node, row, group_rows, aliases, proj=None):
    if node[0] == "LIT":
        return node[1]
    if node[0] == "COL":
        if row is None and group_rows:
            row = group_rows[0]
        return _resolve_col(row or {}, aliases, node[1], node[2], proj=proj)
    if node[0] == "AGG":
        return _eval_agg(node[1], node[2], group_rows, aliases)
    raise ValueError(node)

def _eval_3vl(node, row, group_rows, aliases, proj=None):
    k = node[0]
    if k == "NOT":
        v = _eval_3vl(node[1], row, group_rows, aliases, proj)
        return None if v is None else (not v)
    if k == "AND":
        a = _eval_3vl(node[1], row, group_rows, aliases, proj)
        b = _eval_3vl(node[2], row, group_rows, aliases, proj)
        if a is False or b is False:
            return False
        if a is True and b is True:
            return True
        return None
    if k == "OR":
        a = _eval_3vl(node[1], row, group_rows, aliases, proj)
        b = _eval_3vl(node[2], row, group_rows, aliases, proj)
        if a is True or b is True:
            return True
        if a is False and b is False:
            return False
        return None
    if k == "ISNULL":
        v = _eval_val(node[1], row, group_rows, aliases, proj)
        return (v is not None) if node[2] else (v is None)
    if k == "IN":
        lv = _eval_val(node[1], row, group_rows, aliases, proj)
        saw_null = False
        for it in node[2]:
            rv = _eval_val(it, row, group_rows, aliases, proj)
            if lv is None or rv is None:
                saw_null = True
            elif lv == rv:
                return True
        return None if saw_null else False
    if k == "CMP":
        _, op, lnode, rnode = node
        lv = _eval_val(lnode, row, group_rows, aliases, proj)
        rv = _eval_val(rnode, row, group_rows, aliases, proj)
        if lv is None or rv is None:
            return None
        if op == "=": return lv == rv
        if op == "!=": return lv != rv
        if op == "<": return lv < rv
        if op == "<=": return lv <= rv
        if op == ">": return lv > rv
        return lv >= rv
    raise ValueError(node)

def run_query(tables: dict, sql: str) -> list[dict]:
    p = _Parser(_tokenize(sql))
    p.take_kw("SELECT")
    sel_items = []
    while True:
        if p.is_op("*"):
            p.take_op("*")
            sel_items.append((("STAR",), None))
        else:
            expr = p.take_val_expr()
            alias = None
            if p.is_kw("AS"):
                p.take_kw("AS")
                alias = p.take_ident()
            sel_items.append((expr, alias))
        if p.is_op(","):
            p.take_op(",")
        else:
            break
    p.take_kw("FROM")
    base_tbl = p.take_ident()
    if base_tbl not in tables:
        raise ValueError(f"Unknown table: {base_tbl}")
    base_alias = base_tbl
    if p.is_kw("AS"):
        p.take_kw("AS"); base_alias = p.take_ident()
    elif p.peek() and p.peek()[0] == "ID":
        base_alias = p.take_ident()
    joins = []
    while p.is_kw("INNER") or p.is_kw("LEFT"):
        jtype = p.toks[p.i][1]; p.i += 1
        p.take_kw("JOIN")
        jt = p.take_ident()
        if jt not in tables:
            raise ValueError(f"Unknown table: {jt}")
        ja = jt
        if p.is_kw("AS"):
            p.take_kw("AS"); ja = p.take_ident()
        elif p.peek() and p.peek()[0] == "ID":
            ja = p.take_ident()
        p.take_kw("ON")
        lc = p.take_colref()
        p.take_op("=")
        rc = p.take_colref()
        joins.append((jtype, jt, ja, lc, rc))
    where_ast = None
    if p.is_kw("WHERE"):
        p.take_kw("WHERE"); where_ast = p.parse_cond()
    group_cols = []
    if p.is_kw("GROUP"):
        p.take_kw("GROUP"); p.take_kw("BY")
        group_cols.append(p.take_colref())
        while p.is_op(","):
            p.take_op(","); group_cols.append(p.take_colref())
    having_ast = None
    if p.is_kw("HAVING"):
        p.take_kw("HAVING"); having_ast = p.parse_cond()
    order_items = []
    if p.is_kw("ORDER"):
        p.take_kw("ORDER"); p.take_kw("BY")
        while True:
            ref = p.take_val_expr()
            desc = False
            if p.is_kw("DESC"):
                p.take_kw("DESC"); desc = True
            elif p.is_kw("ASC"):
                p.take_kw("ASC")
            order_items.append((ref, desc))
            if p.is_op(","):
                p.take_op(",")
            else:
                break
    limit = None
    if p.is_kw("LIMIT"):
        p.take_kw("LIMIT")
        t = p.peek()
        if not t or t[0] != "NUM" or not isinstance(t[1], int):
            raise ValueError("Invalid LIMIT")
        limit = t[1]; p.i += 1
    offset = 0
    if p.is_kw("OFFSET"):
        p.take_kw("OFFSET")
        t = p.peek()
        if not t or t[0] != "NUM" or not isinstance(t[1], int):
            raise ValueError("Invalid OFFSET")
        offset = t[1]; p.i += 1
    if p.peek() is not None:
        raise ValueError(f"Unexpected trailing token: {p.peek()}")

    def cols_of(tname):
        s = set()
        for r in tables[tname]:
            s.update(r.keys())
        return s

    aliases = {base_alias: cols_of(base_tbl)}
    alias_order = [base_alias]
    rows = [{base_alias: dict(r)} for r in tables[base_tbl]]
    for jtype, jt, ja, lc, rc in joins:
        aliases[ja] = cols_of(jt)
        alias_order.append(ja)
        new_rows = []
        rtable = tables[jt]
        for lr in rows:
            matched = False
            for rr in rtable:
                cand = dict(lr)
                cand[ja] = dict(rr)
                lv = _resolve_col(cand, aliases, lc[1], lc[2])
                rv = _resolve_col(cand, aliases, rc[1], rc[2])
                if lv is not None and rv is not None and lv == rv:
                    new_rows.append(cand)
                    matched = True
            if jtype == "LEFT" and not matched:
                cand = dict(lr)
                cand[ja] = None
                new_rows.append(cand)
        rows = new_rows

    if where_ast is not None:
        rows = [r for r in rows if _eval_3vl(where_ast, r, None, aliases) is True]

    is_agg = bool(group_cols) or any(_has_agg(e) for e, _ in sel_items)
    if is_agg:
        groups = defaultdict(list)
        if group_cols:
            for r in rows:
                key = tuple(_resolve_col(r, aliases, c[1], c[2]) for c in group_cols)
                groups[key].append(r)
            grouped = list(groups.values())
        else:
            grouped = [rows]
        projected = []
        for g in grouped:
            rec = {}
            rep = g[0] if g else None
            for expr, al in sel_items:
                if expr[0] == "STAR":
                    raise ValueError("Cannot use * with GROUP BY")
                val = _eval_val(expr, rep, g, aliases)
                name = al if al is not None else (expr[2] if expr[0] == "COL" else expr[3])
                rec[name] = val
            if having_ast is None or _eval_3vl(having_ast, rep, g, aliases, proj=rec) is True:
                projected.append((rec, rep, g))
    else:
        projected = []
        for r in rows:
            rec = {}
            for expr, al in sel_items:
                if expr[0] == "STAR":
                    for ao in alias_order:
                        sub = r.get(ao) or {}
                        for k, v in sub.items():
                            rec[k] = v
                else:
                    val = _eval_val(expr, r, None, aliases)
                    name = al if al is not None else expr[2]
                    rec[name] = val
            projected.append((rec, r, None))

    if order_items:
        def cmp_rows(a, b):
            for ref, desc in order_items:
                va = _eval_val(ref, a[1], a[2], aliases, proj=a[0])
                vb = _eval_val(ref, b[1], b[2], aliases, proj=b[0])
                if va is None and vb is None:
                    continue
                if va is None:
                    return -1 if desc else 1
                if vb is None:
                    return 1 if desc else -1
                if va != vb:
                    if va < vb:
                        return 1 if desc else -1
                    return -1 if desc else 1
            return 0
        projected.sort(key=cmp_to_key(cmp_rows))

    out = [x[0] for x in projected]
    if offset:
        out = out[offset:]
    if limit is not None:
        out = out[:limit]
    return out
''',
}
