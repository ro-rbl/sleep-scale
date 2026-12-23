from __future__ import annotations

from sleep_scale.models import Task

TASKS_PART2: list[Task] = [
    Task(
        task_id="spreadsheet_eval",
        title="Spreadsheet Formula Evaluator",
        difficulty="medium",
        category="graphs",
        prompt="""
Implement `eval_sheet(cells: dict[str, int | float | str]) -> dict[str, float | str]`:

- Cell coordinates are case-insensitive `A1`..`Z99` (single letter `A-Z`, row `1-99`). Return keys matching the input keys (uppercased if canonicalized — assume input keys are uppercase in tests).
- Non-string values (`int`/`float`) become `float`.
- Strings NOT starting with `'='` remain unchanged as `str`.
- Strings starting with `'='` are formulas:
  - Literals: numbers (int/float).
  - Cell references: e.g. `A1`, `B12` (case-insensitive). Missing cell evaluates to `0.0`.
  - Binary ops: `+`, `-`, `*`, `/` with standard precedence and parentheses; unary `-` and `+`.
  - Comparisons (only inside `IF` condition): `=`, `!=`, `<`, `<=`, `>`, `>=` (numeric).
  - Functions (case-insensitive):
    - `SUM(arg, ...)`, `AVG(arg, ...)`, `MIN(arg, ...)`, `MAX(arg, ...)` where each `arg` can be a range `A1:B3` (inclusive rectangle, even if reversed like `B3:A1`) or an expression.
    - Inside a range: include only cells that exist in `cells` AND evaluate to a number (`int`/`float`); ignore missing cells and string-valued cells. If a range/args contain NO numeric values, `SUM` returns `0.0`, while `AVG`, `MIN`, `MAX` raise `ValueError`.
    - `IF(cond, true_expr, false_expr)` — evaluate `cond` (comparison or numeric truthiness `!= 0`), return evaluated chosen branch (must NOT evaluate the unchosen branch if it would divide by zero, though cycle checks on referenced cells in the chosen branch still apply!).
- Raise `ValueError` on cycles, syntax errors, referencing a non-numeric string cell in arithmetic, unknown function, or division by zero.
""",
        tests="""
import unittest
from solution import eval_sheet

class TestSpreadsheet(unittest.TestCase):
    def test_basic_and_ranges(self):
        out = eval_sheet({
            "A1": 10,
            "A2": 20,
            "A3": "label",
            "B1": "=A1 + A2 * 2",
            "B2": "=SUM(A1:A3)",
            "B3": "=AVG(A1:A3)",
            "C1": "=MIN(A1:B2)",
            "C2": "=MAX(B2:A1)",
            "C3": "=Z99 + 5",
        })
        self.assertEqual(out["A3"], "label")
        self.assertAlmostEqual(out["B1"], 50.0)
        self.assertAlmostEqual(out["B2"], 30.0)
        self.assertAlmostEqual(out["B3"], 15.0)
        self.assertAlmostEqual(out["C1"], 10.0)
        self.assertAlmostEqual(out["C2"], 50.0)
        self.assertAlmostEqual(out["C3"], 5.0)

    def test_if_lazy_and_comparisons(self):
        out = eval_sheet({
            "A1": 0,
            "A2": 10,
            "B1": "=IF(A1 = 0, -1, A2 / A1)",
            "B2": "=IF(A2 >= 10, (A2 + 2) / 3, 999)",
            "B3": "=IF(A1 != 0, 1, 2)",
        })
        self.assertAlmostEqual(out["B1"], -1.0)
        self.assertAlmostEqual(out["B2"], 4.0)
        self.assertAlmostEqual(out["B3"], 2.0)

    def test_errors(self):
        with self.assertRaises(ValueError):
            eval_sheet({"A1": "=B1+1", "B1": "=A1+1"})
        with self.assertRaises(ValueError):
            eval_sheet({"A1": "=A1"})
        with self.assertRaises(ValueError):
            eval_sheet({"A1": "hi", "A2": "=A1 + 1"})
        with self.assertRaises(ValueError):
            eval_sheet({"A1": "=1 / 0"})
        with self.assertRaises(ValueError):
            eval_sheet({"A1": "=AVG(Z1:Z3)"})
        with self.assertRaises(ValueError):
            eval_sheet({"A1": "=FOO(1)"})
""",
    ),
    Task(
        task_id="token_bucket_sim",
        title="Atomic Two-Tier Token Bucket Simulator",
        difficulty="medium",
        category="systems",
        prompt="""
Implement `simulate_rate_limiter`:

```python
def simulate_rate_limiter(
    global_capacity: float,
    global_refill_rate: float,
    user_capacity: float,
    user_refill_rate: float,
    requests: list[tuple[str, str, float, float]],
) -> list[tuple[str, bool, float]]:
```
- Each request is `(req_id, user_id, timestamp, cost)`.
- Requests are given in non-decreasing `timestamp` order. (Raise `ValueError` if timestamps decrease or `cost < 0` or any capacity `<= 0` or refill rate `< 0`.)
- Both the single global bucket and each user's bucket start **full** (at `capacity`) on the first request timestamp (for a user, on their first appearance).
- On a request at time `t`:
  1. Refill the global bucket by `(t - global_last_t) * global_refill_rate`, capped at `global_capacity`.
  2. Refill `user_id`'s bucket by `(t - user_last_t) * user_refill_rate`, capped at `user_capacity`.
  3. **Atomic check:** If `cost <= global_tokens + 1e-12` AND `cost <= user_tokens + 1e-12`:
     - Deduct `cost` from both buckets (clamping tiny negative float noise to `0.0`).
     - Append `(req_id, True, 0.0)`.
  4. Otherwise, **deduct NOTHING from either bucket**:
     - Compute the minimum additional wait time (in seconds, `>= 0.0`) until BOTH buckets have at least `cost` tokens (assuming no other requests arrive).
     - If `cost > global_capacity` or `cost > user_capacity`, or a deficit bucket has `refill_rate == 0`, return `math.inf` as the wait time.
     - Append `(req_id, False, wait)`.
""",
        tests="""
import math
import unittest
from solution import simulate_rate_limiter

class TestRateLimiter(unittest.TestCase):
    def test_atomic_no_leak(self):
        # Global cap 10, user cap 5. u1 uses 5 at t=0 -> global=5, u1=0.
        # u1 asks for 3 at t=0 -> denied (user needs 3s at 1/s), global MUST stay 5!
        # u2 asks for 5 at t=0 -> allowed!
        reqs = [
            ("r1", "u1", 0.0, 5.0),
            ("r2", "u1", 0.0, 3.0),
            ("r3", "u2", 0.0, 5.0),
        ]
        res = simulate_rate_limiter(10.0, 1.0, 5.0, 1.0, reqs)
        self.assertEqual(res[0], ("r1", True, 0.0))
        self.assertEqual(res[1][0], "r2")
        self.assertFalse(res[1][1])
        self.assertAlmostEqual(res[1][2], 3.0)
        self.assertEqual(res[2], ("r3", True, 0.0))

    def test_wait_is_max_of_both_buckets(self):
        # Global cap 4 rate 1, user cap 4 rate 2.
        # u1 takes 4 at t=0 -> g=0, u1=0.
        # At t=1 -> g=1, u1=2. u1 asks for 3: g needs 2/1=2s, u1 needs 1/2=0.5s -> wait 2.0s.
        reqs = [("r1", "u1", 0.0, 4.0), ("r2", "u1", 1.0, 3.0)]
        res = simulate_rate_limiter(4.0, 1.0, 4.0, 2.0, reqs)
        self.assertFalse(res[1][1])
        self.assertAlmostEqual(res[1][2], 2.0)

    def test_refill_cap_and_impossible(self):
        reqs = [
            ("r1", "u1", 0.0, 5.0),
            ("r2", "u1", 100.0, 6.0),  # exceeds cap 5 -> inf
            ("r3", "u1", 100.0, 5.0),  # allowed because capped at 5
        ]
        res = simulate_rate_limiter(10.0, 1.0, 5.0, 1.0, reqs)
        self.assertEqual(res[1], ("r2", False, math.inf))
        self.assertEqual(res[2], ("r3", True, 0.0))

        res0 = simulate_rate_limiter(5.0, 0.0, 5.0, 1.0, [("a", "u1", 0.0, 5.0), ("b", "u1", 10.0, 1.0)])
        self.assertEqual(res0[1], ("b", False, math.inf))

    def test_validation(self):
        with self.assertRaises(ValueError):
            simulate_rate_limiter(5, 1, 5, 1, [("a", "u", 2.0, 1.0), ("b", "u", 1.0, 1.0)])
        with self.assertRaises(ValueError):
            simulate_rate_limiter(5, 1, 5, 1, [("a", "u", 0.0, -1.0)])
        with self.assertRaises(ValueError):
            simulate_rate_limiter(0, 1, 5, 1, [])
        with self.assertRaises(ValueError):
            simulate_rate_limiter(5, -1, 5, 1, [])
""",
    ),
    Task(
        task_id="myers_diff_patch",
        title="Minimal Line Diff, Patch & 3-Way Merge",
        difficulty="hard",
        category="algorithms",
        prompt="""
Implement three functions on lists of strings (lines):

1. `diff_lines(old: list[str], new: list[str]) -> list[tuple[str, list[str]]]`
   - Return a **minimal** edit script (minimizing total deleted + inserted line count, i.e., LCS-optimal).
   - Each op is `("equal", lines)`, `("delete", lines)`, or `("insert", lines)` with non-empty `lines`.
   - Merge consecutive ops of the same tag.
   - For any edit region (adjacent delete + insert), emit `"delete"` before `"insert"`.

2. `apply_patch(old: list[str], ops: list[tuple[str, list[str]]]) -> list[str]`
   - Apply `ops` strictly to `old` and return the reconstructed `new`.
   - Raise `ValueError` if an `"equal"` or `"delete"` segment doesn't match `old` at the current cursor, if `old` is not fully consumed, or if an op tag is unknown.

3. `three_way_merge(base: list[str], ours: list[str], theirs: list[str]) -> tuple[list[str], bool]`
   - Perform a clean 3-way merge relative to `base`.
   - Non-overlapping edits on `base` (including insertions at different positions) merge cleanly.
   - Identical edits by both `ours` and `theirs` merge cleanly (keep once, no conflict).
   - Conflicting edits (both modify/delete the same base region differently, or insert different lines at the same gap) set `has_conflict = True` and emit:
     `["<<<<<<< OURS", *our_chunk, "=======", *their_chunk, ">>>>>>> THEIRS"]`.
   - Return `(merged_lines, has_conflict)`.
""",
        tests="""
import unittest
from solution import diff_lines, apply_patch, three_way_merge

class TestDiffMerge(unittest.TestCase):
    def test_diff_and_patch_minimal(self):
        cases = [
            ([], [], 0),
            ([], ["a", "b"], 2),
            (["a", "b"], [], 2),
            (["a", "b", "c"], ["a", "b", "c"], 0),
            (["a", "b", "c", "d"], ["a", "x", "c", "d"], 2),
            (["a", "b", "c", "a", "b", "b", "a"], ["c", "b", "a", "b", "a", "c"], 5),
        ]
        for old, new, expected_cost in cases:
            ops = diff_lines(old, new)
            cost = sum(len(lines) for tag, lines in ops if tag != "equal")
            self.assertEqual(cost, expected_cost, msg=f"{old} -> {new}: {ops}")
            for i in range(len(ops) - 1):
                self.assertNotEqual(ops[i][0], ops[i + 1][0])
            self.assertEqual(apply_patch(old, ops), new)

    def test_apply_patch_errors(self):
        with self.assertRaises(ValueError):
            apply_patch(["a"], [("equal", ["b"])])
        with self.assertRaises(ValueError):
            apply_patch(["a", "b"], [("equal", ["a"])])
        with self.assertRaises(ValueError):
            apply_patch(["a"], [("bogus", ["a"])])

    def test_three_way_clean(self):
        base = ["a", "b", "c", "d", "e"]
        ours = ["a", "B", "c", "d", "e"]
        theirs = ["a", "b", "c", "D", "e"]
        merged, conflict = three_way_merge(base, ours, theirs)
        self.assertFalse(conflict)
        self.assertEqual(merged, ["a", "B", "c", "D", "e"])

        # Identical change on both sides -> no conflict
        merged2, conflict2 = three_way_merge(base, ours, list(ours))
        self.assertFalse(conflict2)
        self.assertEqual(merged2, ours)

        # Insertions at different positions
        m3, c3 = three_way_merge(["a", "b"], ["X", "a", "b"], ["a", "b", "Y"])
        self.assertFalse(c3)
        self.assertEqual(m3, ["X", "a", "b", "Y"])

    def test_three_way_conflict(self):
        base = ["a", "b", "c"]
        ours = ["a", "X", "c"]
        theirs = ["a", "Y", "c"]
        merged, conflict = three_way_merge(base, ours, theirs)
        self.assertTrue(conflict)
        self.assertEqual(merged, ["a", "<<<<<<< OURS", "X", "=======", "Y", ">>>>>>> THEIRS", "c"])

        # Different inserts at same gap
        m2, c2 = three_way_merge(["a", "b"], ["a", "X", "b"], ["a", "Y", "b"])
        self.assertTrue(c2)
        self.assertEqual(m2, ["a", "<<<<<<< OURS", "X", "=======", "Y", ">>>>>>> THEIRS", "b"])
""",
    ),
    Task(
        task_id="json_patch_rfc6902",
        title="Atomic RFC 6902 JSON Patch Engine",
        difficulty="hard",
        category="spec",
        prompt="""
Implement `apply_json_patch(doc, patch: list[dict])`:

- Implements RFC 6902 (`add`, `remove`, `replace`, `move`, `copy`, `test`) with RFC 6901 JSON Pointer.
- **Must NOT mutate the input `doc`** (return a new deep-copied document).
- **Atomic:** if ANY operation fails, raise `ValueError` (original `doc` remains untouched).
- JSON Pointer rules:
  - `""` refers to the whole root document.
  - Otherwise MUST start with `"/"`.
  - Unescape `~1` -> `/` and `~0` -> `~` (in that exact order, so `~01` -> `~1`, NOT `/`).
  - Array indices: non-negative decimal integer with NO leading zeros (except `"0"`). `"-"` is valid ONLY for `add` (and target of `move`/`copy`) to append at the end of a list.
  - Reject out-of-range array indices (for `add`, `0 <= idx <= len(arr)`; for `remove`/`replace`/read, `0 <= idx < len(arr)`).
- Operation rules:
  - `add`: requires `path`, `value`. Replaces existing object key, inserts into array, or sets root if `path == ""`. Parent must exist!
  - `remove`: requires `path`. Target must exist (cannot remove root `""`).
  - `replace`: requires `path`, `value`. Target must exist (or root `""`).
  - `move`: requires `from`, `path`. Reject if `path` is a proper descendant of `from` (e.g. `from="/a"`, `path="/a/b"`). Remove then add (no-op if `from == path` and exists).
  - `copy`: requires `from`, `path`. Deep-copy value so later edits don't alias.
  - `test`: requires `path`, `value`. Deep equality with **JSON types**: `True != 1` and `False != 0`! (Raise `ValueError` if not equal or missing.)
""",
        tests="""
import copy
import unittest
from solution import apply_json_patch

class TestJsonPatch(unittest.TestCase):
    def test_ops_and_immutability(self):
        doc = {"a": "foo", "b": [1, 2, 3], "c": {"x": 1}}
        orig = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b/-", "value": 4},
            {"op": "add", "path": "/b/0", "value": 0},
            {"op": "remove", "path": "/a"},
            {"op": "replace", "path": "/c/x", "value": 99},
            {"op": "copy", "from": "/c", "path": "/c2"},
            {"op": "replace", "path": "/c2/x", "value": 7},
            {"op": "move", "from": "/c2", "path": "/moved"},
            {"op": "test", "path": "/moved/x", "value": 7},
        ]
        res = apply_json_patch(doc, patch)
        self.assertEqual(doc, orig)
        self.assertEqual(res, {"b": [0, 1, 2, 3, 4], "c": {"x": 99}, "moved": {"x": 7}})

    def test_pointer_escaping_and_root(self):
        doc = {"a/b": 1, "m~n": 2, "~1": 3}
        res = apply_json_patch(doc, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/m~0n", "value": 20},
            {"op": "replace", "path": "/~01", "value": 30},
        ])
        self.assertEqual(res, {"a/b": 10, "m~n": 20, "~1": 30})
        self.assertEqual(apply_json_patch({"a": 1}, [{"op": "add", "path": "", "value": [1, 2]}]), [1, 2])
        self.assertEqual(apply_json_patch({"a": 1}, [{"op": "replace", "path": "", "value": 42}]), 42)

    def test_bool_vs_int_and_errors(self):
        with self.assertRaises(ValueError):
            apply_json_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(ValueError):
            apply_json_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])
        with self.assertRaises(ValueError):
            apply_json_patch([1, 2], [{"op": "replace", "path": "/01", "value": 9}])
        with self.assertRaises(ValueError):
            apply_json_patch([1, 2], [{"op": "remove", "path": "/-"}])
        with self.assertRaises(ValueError):
            apply_json_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        with self.assertRaises(ValueError):
            apply_json_patch({"a": 1}, [{"op": "add", "path": "/missing/child", "value": 2}])
        with self.assertRaises(ValueError):
            apply_json_patch({"a": 1}, [{"op": "replace", "path": "no_slash", "value": 2}])
        with self.assertRaises(ValueError):
            apply_json_patch({"a": 1}, [{"op": "remove", "path": ""}])
        # Atomicity on failure
        d = {"a": 1}
        with self.assertRaises(ValueError):
            apply_json_patch(d, [{"op": "add", "path": "/b", "value": 2}, {"op": "test", "path": "/a", "value": 99}])
        self.assertEqual(d, {"a": 1})
""",
    ),
    Task(
        task_id="regex_engine",
        title="Thompson NFA Regex Engine (No re module)",
        difficulty="hard",
        category="algorithms",
        prompt="""
Implement a Thompson NFA regex engine **without importing `re`**:

1. `regex_fullmatch(pattern: str, text: str) -> bool`
   - Return `True` iff the entire `text` matches `pattern`.
2. `regex_search(pattern: str, text: str) -> tuple[int, int] | None`
   - Return `(start, end)` of the **leftmost, then longest** match of `pattern` in `text`, or `None` if no match exists. (Note: empty matches like `a*` on `"bbb"` return `(0, 0)`.)

Supported syntax:
- Literals, `.` (matches any char except `\\n`).
- Quantifiers: `*` (0+), `+` (1+), `?` (0 or 1). (Apply to preceding atom; reject dangling `*`/`+`/`?` or `**`.)
- Alternation `|` and grouping `(...)`.
- Character classes `[abc]`, `[a-z]`, negated `[^a-z]`, escaped chars inside/outside classes.
- Shorthand escapes (both outside and inside `[...]`): `\\d` (`[0-9]`), `\\w` (`[A-Za-z0-9_]`), `\\s` (`[ \\t\\n\\r\\f\\v]`).
- Raise `ValueError` on invalid regex (unmatched parens, unclosed `[`, trailing `\\`, invalid quantifier).
- Must execute in polynomial/linear time (no catastrophic backtracking on `(a+)+b` against `"a"*25 + "c"`).
""",
        tests="""
import inspect
import unittest
import solution
from solution import regex_fullmatch, regex_search

class TestRegexEngine(unittest.TestCase):
    def test_no_re_import(self):
        src = inspect.getsource(solution)
        for line in src.splitlines():
            s = line.strip()
            self.assertFalse(s.startswith("import re") or s.startswith("from re "), msg=s)

    def test_fullmatch(self):
        self.assertTrue(regex_fullmatch("", ""))
        self.assertFalse(regex_fullmatch("", "a"))
        self.assertTrue(regex_fullmatch("a|b", "b"))
        self.assertTrue(regex_fullmatch("(ab|cd)+e?", "abcdab"))
        self.assertTrue(regex_fullmatch("(ab|cd)+e?", "cde"))
        self.assertFalse(regex_fullmatch("(ab|cd)+e?", "e"))
        self.assertTrue(regex_fullmatch("a.c", "axc"))
        self.assertFalse(regex_fullmatch("a.c", "a\\nc"))
        self.assertTrue(regex_fullmatch(r"\\d+-\\w+\\s+[^0-9]+", "42-foo_1   bar!"))
        self.assertTrue(regex_fullmatch(r"[a-z\\d]+", "a7z"))
        self.assertTrue(regex_fullmatch(r"a\\+b\\*c", "a+b*c"))

    def test_search_leftmost_longest(self):
        self.assertEqual(regex_search("a|ab", "zzabzz"), (2, 4))
        self.assertEqual(regex_search(r"\\d+", "abc 123 def 456"), (4, 7))
        self.assertEqual(regex_search("a*", "bbb"), (0, 0))
        self.assertIsNone(regex_search("xyz", "abxy"))

    def test_no_catastrophic_backtracking(self):
        self.assertFalse(regex_fullmatch("(a+)+b", "a" * 28 + "c"))
        self.assertTrue(regex_fullmatch("(a+)+b", "a" * 28 + "b"))
        self.assertIsNone(regex_search("(a+)+b", "a" * 28 + "c"))

    def test_invalid(self):
        for bad in ["(", ")", "a(b", "[abc", "*", "+a", "a**", "a\\\\", "a["]:
            with self.assertRaises(ValueError, msg=bad):
                regex_fullmatch(bad, "")
""",
    ),
    Task(
        task_id="bit_pack_varint",
        title="Canonical Huffman Binary Codec",
        difficulty="hard",
        category="encoding",
        prompt="""
Implement a deterministic, self-contained canonical Huffman codec on raw `bytes`:

1. `huffman_encode(data: bytes) -> bytes`
2. `huffman_decode(blob: bytes) -> bytes`

Requirements:
- Exact lossless round-trip for ANY `bytes`, including:
  - empty `b""`
  - single unique byte repeated 1 or many times (`b"x"`, `b"x" * 1000`)
  - all 256 byte values (`bytes(range(256))`)
  - skewed/compressible text (for `b"aaaaabbbcc" * 200`, `len(huffman_encode(data))` MUST be strictly less than `len(data)`).
- **Deterministic:** calling `huffman_encode(data)` twice returns identical bytes.
- Build a real canonical Huffman codebook (serialize code lengths or compact symbol table + original byte length in the header, then pack code bits cleanly; any unused padding bits in the final byte must be `0`).
- **Do NOT use `zlib`, `gzip`, `bz2`, or `lzma`.**
- `huffman_decode` must raise `ValueError` on ANY malformed input:
  - truncated header or truncated bitstream
  - non-zero trailing padding bits or extra unexpected trailing bytes
  - invalid/over-subscribed Huffman code lengths or undecodable bit sequence
""",
        tests="""
import inspect
import unittest
import solution
from solution import huffman_encode, huffman_decode

class TestHuffman(unittest.TestCase):
    def test_no_builtin_compressors(self):
        src = inspect.getsource(solution)
        for mod in ["zlib", "gzip", "bz2", "lzma"]:
            self.assertNotIn(f"import {mod}", src)

    def test_roundtrip_and_compression(self):
        samples = [
            b"",
            b"x",
            b"x" * 500,
            b"ab" * 250,
            bytes(range(256)),
            b"aaaaabbbcc" * 200,
            bytes([0, 255, 1, 254, 0, 0, 0, 128, 127]),
        ]
        for s in samples:
            enc1 = huffman_encode(s)
            enc2 = huffman_encode(s)
            self.assertEqual(enc1, enc2)
            self.assertEqual(huffman_decode(enc1), s, msg=f"len={len(s)}")

        skewed = b"aaaaabbbcc" * 200
        self.assertLess(len(huffman_encode(skewed)), len(skewed) // 2)
        single = b"z" * 1000
        self.assertLess(len(huffman_encode(single)), 300)

    def test_corrupt_inputs(self):
        enc = huffman_encode(b"hello world! " * 30)
        with self.assertRaises(ValueError):
            huffman_decode(b"")
        with self.assertRaises(ValueError):
            huffman_decode(enc[:-1])
        with self.assertRaises(ValueError):
            huffman_decode(enc[:2])
        with self.assertRaises(ValueError):
            huffman_decode(enc + b"\\x00")
        with self.assertRaises(ValueError):
            huffman_decode(enc + b"\\xff")
""",
    ),
    Task(
        task_id="min_cost_flow_assign",
        title="Min-Cost Flow Worker-Job Assignment",
        difficulty="hard",
        category="graphs",
        prompt="""
Implement `assign_workers`:

```python
def assign_workers(
    cost_matrix: list[list[int]],
    worker_caps: list[int],
    job_demands: list[int],
    forbidden: set[tuple[int, int]] | None = None,
) -> tuple[int, dict[tuple[int, int], int]] | None:
```
- `W = len(worker_caps)` workers (`0..W-1`), `J = len(job_demands)` jobs (`0..J-1`).
- `cost_matrix[w][j]` is the integer cost per unit assigned from worker `w` to job `j` (may be negative, zero, or positive!).
- Each worker `w` can supply **at most** `worker_caps[w]` units.
- Each job `j` must receive **exactly** `job_demands[j]` units.
- Pairs `(w, j)` in `forbidden` cannot be assigned any positive units.
- Find an integer assignment minimizing total cost `sum(units * cost_matrix[w][j])`.
- Return `(total_cost, allocations)` where `allocations` maps `(w, j) -> units` for entries with `units > 0`.
- Return `None` if it is impossible to satisfy all `job_demands`.
- Handle `sum(job_demands) == 0` -> return `(0, {})`.
- Use successive shortest augmenting path (SPFA or Johnson potentials + Dijkstra).
- Raise `ValueError` if matrix dimensions don't match `W x J` or any cap/demand is negative.
""",
        tests="""
import unittest
from solution import assign_workers

class TestMinCostFlow(unittest.TestCase):
    def _verify_alloc(self, cost, caps, demands, forb, res, expected_cost):
        self.assertIsNotNone(res)
        total, alloc = res
        self.assertEqual(total, expected_cost)
        w_used = [0] * len(caps)
        j_got = [0] * len(demands)
        recomp = 0
        for (w, j), u in alloc.items():
            self.assertGreater(u, 0)
            self.assertNotIn((w, j), forb)
            w_used[w] += u
            j_got[j] += u
            recomp += u * cost[w][j]
        for w in range(len(caps)):
            self.assertLessEqual(w_used[w], caps[w])
        self.assertEqual(j_got, demands)
        self.assertEqual(recomp, expected_cost)

    def test_basic_and_forbidden(self):
        cost = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
        res = assign_workers(cost, [1, 1, 1], [1, 1, 1])
        # w0->j1(1), w1->j0(2), w2->j2(2) => 5
        self._verify_alloc(cost, [1, 1, 1], [1, 1, 1], set(), res, 5)

        forb = {(1, 0), (2, 2)}
        res2 = assign_workers(cost, [1, 1, 1], [1, 1, 1], forb)
        # w0->j2(3), w1->j1(0), w2->j0(3) => 6
        self._verify_alloc(cost, [1, 1, 1], [1, 1, 1], forb, res2, 6)

    def test_capacities_and_negative_costs(self):
        cost = [[-5, 2], [1, -3]]
        res = assign_workers(cost, [3, 3], [2, 2])
        # w0->j0(2)=-10, w1->j1(2)=-6 => -16
        self._verify_alloc(cost, [3, 3], [2, 2], set(), res, -16)

        cost2 = [[1, 100], [1, 1]]
        res2 = assign_workers(cost2, [2, 2], [3, 1])
        # w0->j0(2)=2, w1->j0(1)=1, w1->j1(1)=1 => 4
        self._verify_alloc(cost2, [2, 2], [3, 1], set(), res2, 4)

    def test_infeasible_and_zero(self):
        self.assertEqual(assign_workers([[1]], [2], [0]), (0, {}))
        self.assertIsNone(assign_workers([[1, 2]], [1], [1, 1]))
        self.assertIsNone(assign_workers([[1, 2]], [2], [1, 1], {(0, 1)}))

    def test_validation(self):
        with self.assertRaises(ValueError):
            assign_workers([[1]], [1, 1], [1])
        with self.assertRaises(ValueError):
            assign_workers([[1]], [-1], [1])
        with self.assertRaises(ValueError):
            assign_workers([[1]], [1], [-1])
""",
    ),
    Task(
        task_id="sql_mini_engine",
        title="In-Memory Mini SQL Query Engine",
        difficulty="hard",
        category="systems",
        prompt="""
Implement `run_query(tables: dict[str, list[dict]], sql: str) -> list[dict]`:

- **Do NOT use `sqlite3`.**
- `tables` maps table name -> list of row dicts (values are `int`, `float`, `str`, `bool`, or `None` for NULL).
- Optional trailing `;`. SQL keywords are case-insensitive; table/column names are case-sensitive (matching input dicts).
- Supported clauses (in standard order):
  - `SELECT <items>`: `*`, `col`, `table.col`, `expr AS alias`, aggregates `COUNT(*)`, `COUNT(col)`, `SUM(col)`, `AVG(col)`, `MIN(col)`, `MAX(col)` (optionally with `AS alias`; default output key for `table.col` is `col`, or the raw text like `COUNT(*)` for aggregates).
  - `FROM table` (optional `AS alias` or bare alias `FROM users u`).
  - Zero or more `INNER JOIN t [alias] ON left = right` and `LEFT JOIN t [alias] ON left = right` (LEFT JOIN emits `None` for unmatched right-table columns; `NULL = NULL` does NOT join!).
  - Optional `WHERE <cond>`: `=`, `!=`, `<`, `<=`, `>`, `>=`, `IS NULL`, `IS NOT NULL`, `IN (lit, ...)`, `AND`, `OR`, `NOT`, parentheses `(...)`. Literals: numbers, single-quoted strings (with `''` escaped quote), `NULL`, `TRUE`, `FALSE`.
    - **Three-valued NULL logic** for `WHERE`/`HAVING`: comparisons with `None` yield `UNKNOWN`; `NOT UNKNOWN` is `UNKNOWN`; `TRUE OR UNKNOWN` is `TRUE`; `FALSE AND UNKNOWN` is `FALSE`; only `TRUE` passes the filter!
  - Optional `GROUP BY col1, col2, ...`.
  - Optional `HAVING <cond>` (same boolean expression rules, allowing aggregate functions and `SELECT` aliases).
  - Optional `ORDER BY key [ASC|DESC], ...` (default `ASC`; `None` sorts LAST for `ASC` and FIRST for `DESC`, matching PostgreSQL!).
  - Optional `LIMIT n` and `OFFSET m`.
- Aggregate rules: ignore `None` except `COUNT(*)`. If all values are `None` (or empty group), `COUNT` returns `0`, while `SUM`/`AVG`/`MIN`/`MAX` return `None`.
- Raise `ValueError` on syntax errors or unknown table/column.
""",
        tests="""
import inspect
import unittest
import solution
from solution import run_query

class TestMiniSQL(unittest.TestCase):
    def setUp(self):
        self.tables = {
            "users": [
                {"id": 1, "name": "Alice", "dept": "eng"},
                {"id": 2, "name": "Bob", "dept": "eng"},
                {"id": 3, "name": "Cara", "dept": "sales"},
                {"id": 4, "name": "Dan", "dept": None},
            ],
            "orders": [
                {"id": 10, "user_id": 1, "amount": 100},
                {"id": 11, "user_id": 1, "amount": 50},
                {"id": 12, "user_id": 2, "amount": 200},
                {"id": 13, "user_id": None, "amount": 999},
            ],
        }

    def test_no_sqlite(self):
        self.assertNotIn("sqlite3", inspect.getsource(solution))

    def test_left_join_and_null_semantics(self):
        res = run_query(
            self.tables,
            "SELECT u.name, COUNT(o.id) AS cnt, SUM(o.amount) AS total "
            "FROM users u LEFT JOIN orders o ON u.id = o.user_id "
            "GROUP BY u.name ORDER BY total DESC, u.name ASC;",
        )
        # DESC -> NULL first (Cara, Dan), then Bob(200), Alice(150)
        self.assertEqual(res, [
            {"name": "Cara", "cnt": 0, "total": None},
            {"name": "Dan", "cnt": 0, "total": None},
            {"name": "Bob", "cnt": 1, "total": 200},
            {"name": "Alice", "cnt": 2, "total": 150},
        ])

    def test_where_having_in_limit(self):
        res = run_query(
            self.tables,
            "SELECT u.dept, AVG(o.amount) AS avg_amt, COUNT(*) AS n "
            "FROM users u INNER JOIN orders o ON u.id = o.user_id "
            "WHERE u.name IN ('Alice', 'Bob') AND NOT (o.amount < 50) "
            "GROUP BY u.dept HAVING COUNT(*) >= 2 LIMIT 1 OFFSET 0",
        )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["dept"], "eng")
        self.assertEqual(res[0]["n"], 3)
        self.assertAlmostEqual(res[0]["avg_amt"], 350 / 3)

    def test_three_valued_null_logic(self):
        # Dan has dept=None: (dept != 'eng') is UNKNOWN, NOT UNKNOWN is UNKNOWN -> excluded!
        r1 = run_query(self.tables, "SELECT name FROM users WHERE dept != 'eng' ORDER BY name")
        self.assertEqual([r["name"] for r in r1], ["Cara"])
        # (dept != 'eng') OR (name = 'Dan') -> TRUE for Dan
        r2 = run_query(self.tables, "SELECT name FROM users WHERE dept != 'eng' OR name = 'Dan' ORDER BY name")
        self.assertEqual([r["name"] for r in r2], ["Cara", "Dan"])
        # IS NULL
        r3 = run_query(self.tables, "SELECT name FROM users WHERE dept IS NULL")
        self.assertEqual([r["name"] for r in r3], ["Dan"])
""",
    ),
]
