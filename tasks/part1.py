from __future__ import annotations

from sleep_scale.models import Task

TASKS_PART1: list[Task] = [
    Task(
        task_id="semver_range",
        title="SemVer Comparator & Range Evaluator",
        difficulty="easy-tricky",
        category="parsing",
        prompt="""
Implement two functions in Python:

1. `parse_semver(s: str) -> tuple[int, int, int, tuple[int | str, ...]]`
   - Parse `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`.
   - `MAJOR`, `MINOR`, `PATCH` must be non-negative integers with NO leading zeros (except `"0"`).
   - Ignore `+BUILD` metadata if present (but `+` with empty metadata is invalid).
   - Optional `-PRERELEASE`: dot-separated non-empty identifiers of `[0-9A-Za-z-]`. Numeric-only identifiers become `int` (no leading zeros except `"0"`); others stay `str`.
   - Raise `ValueError` on any invalid version string.

2. `satisfies(version: str, range_expr: str) -> bool`
   - Evaluate whether `version` satisfies an npm-style `range_expr`.
   - `||` splits OR-clauses; whitespace inside a clause splits AND-comparators.
   - Supported comparators: `=`, `>`, `>=`, `<`, `<=`, `~` (tilde), `^` (caret), or bare version (same as `=`).
   - Tilde `~M.m.p`: `>=M.m.p` and `<M.(m+1).0`.
   - Caret `^M.m.p`:
     - If `M > 0`: `>=M.m.p` and `<(M+1).0.0`.
     - If `M == 0` and `m > 0`: `>=0.m.p` and `<0.(m+1).0`.
     - If `M == 0` and `m == 0`: `>=0.0.p` and `<0.0.(p+1)`.
   - SemVer precedence: normal version > prerelease of same `M.m.p`. Prerelease identifiers compare left-to-right: `int < str`, `int` numerically, `str` lexicographically; longer tuple > shorter if prefix matches.
   - **Prerelease rule (npm):** If `version` has a prerelease tag, an AND-clause can match it ONLY IF at least one comparator in that AND-clause has a prerelease tag AND shares the exact same `(M, m, p)` tuple.
   - Raise `ValueError` on empty/invalid `version` or invalid `range_expr`.
""",
        tests="""
import unittest
from solution import parse_semver, satisfies

class TestSemver(unittest.TestCase):
    def test_parse_valid(self):
        self.assertEqual(parse_semver("1.2.3"), (1, 2, 3, ()))
        self.assertEqual(parse_semver("0.0.0+build.1"), (0, 0, 0, ()))
        self.assertEqual(parse_semver("1.0.0-alpha.1+001"), (1, 0, 0, ("alpha", 1)))
        self.assertEqual(parse_semver("2.1.0-0.3.7"), (2, 1, 0, (0, 3, 7)))
        self.assertEqual(parse_semver("1.0.0-01a"), (1, 0, 0, ("01a",)))

    def test_parse_invalid(self):
        for bad in ["", "1.2", "01.2.3", "1.02.3", "1.2.03", "1.2.3-", "1.2.3+", "1.2.3-01", "v1.2.3", "1.2.3.4", "1.2.3-a..b"]:
            with self.assertRaises(ValueError, msg=bad):
                parse_semver(bad)

    def test_basic_and_or(self):
        self.assertTrue(satisfies("1.2.3", "1.2.3"))
        self.assertTrue(satisfies("1.2.3+xyz", "=1.2.3"))
        self.assertTrue(satisfies("1.5.0", ">=1.0.0 <2.0.0"))
        self.assertFalse(satisfies("2.0.0", ">=1.0.0 <2.0.0"))
        self.assertTrue(satisfies("3.0.1", ">=1.0.0 <2.0.0 || >=3.0.0 <=3.0.1"))

    def test_tilde_and_caret(self):
        self.assertTrue(satisfies("1.2.9", "~1.2.3"))
        self.assertFalse(satisfies("1.3.0", "~1.2.3"))
        self.assertTrue(satisfies("1.9.9", "^1.2.3"))
        self.assertFalse(satisfies("2.0.0", "^1.2.3"))
        self.assertTrue(satisfies("0.2.5", "^0.2.3"))
        self.assertFalse(satisfies("0.3.0", "^0.2.3"))
        self.assertTrue(satisfies("0.0.3", "^0.0.3"))
        self.assertFalse(satisfies("0.0.4", "^0.0.3"))

    def test_prerelease_rules(self):
        self.assertFalse(satisfies("1.2.4-alpha.1", ">=1.2.3 <2.0.0"))
        self.assertFalse(satisfies("2.0.0-alpha.0", "^1.0.0"))
        self.assertTrue(satisfies("1.2.3-beta.2", ">1.2.3-alpha.1 <2.0.0"))
        self.assertFalse(satisfies("1.2.4-alpha.1", ">1.2.3-alpha.1 <2.0.0"))
        self.assertTrue(satisfies("1.0.0", ">1.0.0-rc.1"))
        self.assertTrue(satisfies("1.0.0-alpha", ">1.0.0-1"))
        self.assertTrue(satisfies("1.0.0-alpha.1", ">1.0.0-alpha"))
        self.assertTrue(satisfies("1.0.0-alpha.10", ">1.0.0-alpha.2"))
        self.assertTrue(satisfies("1.2.3-beta.1", "^1.2.3-alpha.1"))

    def test_invalid_range(self):
        for bad in ["", "||", ">=1.2", "~=1.2.3", "==1.2.3"]:
            with self.assertRaises(ValueError, msg=bad):
                satisfies("1.2.3", bad)
""",
    ),
    Task(
        task_id="lru_ttl_cache",
        title="LRU Cache with TTL & Deterministic Clock",
        difficulty="easy-tricky",
        category="data-structures",
        prompt="""
Implement `LRUTTLCache`:

```python
class LRUTTLCache:
    def __init__(self, capacity: int, clock=None): ...
```
- `capacity` must be an integer `>= 0` (raise `ValueError` if `< 0`).
- `clock` is a callable returning current time as a `float` (default `time.monotonic`).
- `get(key, default=None)`:
  - If `key` is missing, increment `misses` and return `default`.
  - If `key` is expired (`clock() >= expires_at`), remove it, increment `expirations` AND `misses`, and return `default`.
  - Otherwise mark `key` as most-recently-used, increment `hits`, and return its value.
- `put(key, value, ttl: float | None = None) -> None`:
  - First purge any expired entries (incrementing `expirations` for each removed).
  - If `ttl is not None and ttl <= 0`: if `key` exists (live), remove it without storing, increment `expirations`, and return; if it didn't exist, just return.
  - If `capacity == 0`: do not store anything and return.
  - If `key` already exists, update its value and expiry (`clock() + ttl` if `ttl is not None` else `None`) and move to MRU.
  - Otherwise, if at capacity, evict the least-recently-used live entry (increment `evictions`), then insert `key` as MRU.
- `delete(key) -> bool`:
  - If `key` is expired, remove it, increment `expirations`, return `False`.
  - If `key` is live, remove it and return `True`. Otherwise return `False`.
- `size() -> int`: purge expired entries (counting them in `expirations`) and return count of live entries.
- `stats() -> dict[str, int]`: return `{"hits": ..., "misses": ..., "evictions": ..., "expirations": ...}`.
""",
        tests="""
import unittest
from solution import LRUTTLCache

class FakeClock:
    def __init__(self, t=0.0):
        self.t = t
    def __call__(self):
        return self.t
    def advance(self, dt):
        self.t += dt

class TestLRUTTL(unittest.TestCase):
    def test_basic_lru(self):
        clk = FakeClock()
        c = LRUTTLCache(2, clock=clk)
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.get("a"), 1)
        c.put("c", 3)
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), 1)
        self.assertEqual(c.get("c"), 3)
        self.assertEqual(c.stats(), {"hits": 3, "misses": 1, "evictions": 1, "expirations": 0})

    def test_expired_purged_before_lru_eviction(self):
        clk = FakeClock(10.0)
        c = LRUTTLCache(2, clock=clk)
        c.put("a", 1, ttl=5.0)
        c.put("b", 2, ttl=100.0)
        clk.advance(5.0)  # exactly at expires_at -> expired
        c.put("c", 3)
        self.assertEqual(c.get("b"), 2)
        self.assertEqual(c.get("c"), 3)
        self.assertEqual(c.size(), 2)
        self.assertEqual(c.stats()["evictions"], 0)
        self.assertEqual(c.stats()["expirations"], 1)

    def test_ttl_non_positive_and_none(self):
        clk = FakeClock(0.0)
        c = LRUTTLCache(2, clock=clk)
        c.put("x", 10, ttl=0)
        self.assertEqual(c.size(), 0)
        self.assertEqual(c.stats()["expirations"], 0)
        c.put("x", 10, ttl=5)
        c.put("x", 20, ttl=-1)
        self.assertIsNone(c.get("x"))
        self.assertEqual(c.stats()["expirations"], 1)
        c.put("x", 99, ttl=None)
        clk.advance(10_000)
        self.assertEqual(c.get("x"), 99)

    def test_delete_and_zero_capacity(self):
        clk = FakeClock(0.0)
        c = LRUTTLCache(2, clock=clk)
        c.put("a", 1, ttl=2.0)
        c.put("b", 2)
        clk.advance(3.0)
        self.assertFalse(c.delete("a"))
        self.assertTrue(c.delete("b"))
        self.assertFalse(c.delete("b"))
        self.assertEqual(c.stats()["expirations"], 1)

        z = LRUTTLCache(0, clock=clk)
        z.put("a", 1)
        self.assertEqual(z.size(), 0)
        self.assertEqual(z.get("a", "nope"), "nope")
        with self.assertRaises(ValueError):
            LRUTTLCache(-1)
""",
    ),
    Task(
        task_id="interval_subtract",
        title="Half-Open Interval Set Algebra",
        difficulty="easy-tricky",
        category="intervals",
        prompt="""
Implement three functions on half-open integer intervals `[start, end)` (ignore any empty/inverted interval where `start >= end`):

1. `normalize_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`
   - Drop intervals with `start >= end`, sort, and merge overlapping OR adjacent (`[1, 3)` and `[3, 5)` -> `[1, 5)`).
2. `subtract_intervals(base: list[tuple[int, int]], remove: list[tuple[int, int]]) -> list[tuple[int, int]]`
   - Return the normalized set difference `base \\ remove` in `O((n + m) log (n + m))` time.
3. `intersect_all(lists: list[list[tuple[int, int]]]) -> list[tuple[int, int]]`
   - Return the normalized intersection across all interval lists in `lists`.
   - If `lists` is empty, return `[]`.
   - Must work efficiently when each list is unsorted or has overlapping intervals.
""",
        tests="""
import unittest
from solution import normalize_intervals, subtract_intervals, intersect_all

class TestIntervals(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_intervals([(3, 5), (1, 3), (2, 2), (7, 4), (6, 8)]), [(1, 5), (6, 8)])
        self.assertEqual(normalize_intervals([]), [])

    def test_subtract(self):
        self.assertEqual(subtract_intervals([(0, 10)], [(2, 4), (6, 8)]), [(0, 2), (4, 6), (8, 10)])
        self.assertEqual(subtract_intervals([(0, 5), (5, 10)], [(3, 7)]), [(0, 3), (7, 10)])
        self.assertEqual(subtract_intervals([(1, 5)], [(0, 6)]), [])
        self.assertEqual(subtract_intervals([(1, 5)], [(5, 9), (-2, 1)]), [(1, 5)])
        self.assertEqual(subtract_intervals([], [(1, 2)]), [])
        self.assertEqual(subtract_intervals([(1, 4)], []), [(1, 4)])

    def test_intersect_all(self):
        self.assertEqual(intersect_all([]), [])
        self.assertEqual(intersect_all([[(0, 5), (4, 10)]]), [(0, 10)])
        self.assertEqual(
            intersect_all([
                [(0, 10), (15, 20)],
                [(2, 6), (8, 17)],
                [(5, 16)],
            ]),
            [(5, 6), (8, 10), (15, 16)],
        )
        self.assertEqual(intersect_all([[(0, 3)], [(3, 6)]]), [])

    def test_large(self):
        base = [(i * 4, i * 4 + 3) for i in range(10000)]
        rem = [(i * 4 + 1, i * 4 + 2) for i in range(10000)]
        res = subtract_intervals(base, rem)
        self.assertEqual(len(res), 20000)
        self.assertEqual(res[0], (0, 1))
        self.assertEqual(res[-1], (39998, 39999))
""",
    ),
    Task(
        task_id="rle_escape",
        title="Strict Lossless Escaped Run-Length Codec",
        difficulty="easy-tricky",
        category="encoding",
        prompt="""
Implement a strict, lossless run-length codec for arbitrary Python `str` values:

Format specification:
- `encode_rle(s: str) -> str`:
  - Split `s` into maximal consecutive runs of identical characters `(ch, count)`.
  - Escape `ch` as `esc`:
    - `\\` -> `\\\\`
    - any ASCII digit `'0'..'9'` -> `\\<digit>` (e.g. `'5'` -> `'\\5'`)
    - all other characters (including unicode, whitespace, newlines) remain as-is.
  - If `count == 1`, emit `esc`.
  - If `count >= 2`, emit `f"{count}{esc}"` (decimal digits with no leading zeros).
- `decode_rle(s: str) -> str`:
  - Invert `encode_rle`.
  - Raise `ValueError` on ANY malformed input, including:
    - trailing dangling `\\`
    - invalid escape sequence (anything other than `\\\\` or `\\0`..`\\9`)
    - count with leading zero (e.g. `"03a"` or `"0a"`) or count equal to `1` (e.g. `"1a"`)
    - digits not followed by a character (e.g. `"5"`)
""",
        tests=r"""
import unittest
from solution import encode_rle, decode_rle

class TestRLE(unittest.TestCase):
    def test_encode_exact(self):
        self.assertEqual(encode_rle(""), "")
        self.assertEqual(encode_rle("a"), "a")
        self.assertEqual(encode_rle("aaabbc"), "3a2bc")
        self.assertEqual(encode_rle("a" * 12), "12a")
        self.assertEqual(encode_rle("1"), r"\1")
        self.assertEqual(encode_rle("111"), r"3\1")
        self.assertEqual(encode_rle("\\\\"), r"2\\")
        self.assertEqual(encode_rle("a\nb\n\n"), "a\nb2\n")

    def test_roundtrip_tricky(self):
        samples = [
            "", "0", "0000", "1234567890", r"\\\111222\a",
            "🔥🔥🔥abc   def\t\r\n", "x" * 105 + "9" * 11,
        ]
        for s in samples:
            enc = encode_rle(s)
            self.assertEqual(decode_rle(enc), s, msg=f"failed on {s!r} -> {enc!r}")

    def test_decode_invalid(self):
        for bad in ["\\", r"\a", "abc\\", "0a", "03a", "1a", "12", "3\\", r"3\x", r"01\1", r"1\5"]:
            with self.assertRaises(ValueError, msg=f"should fail: {bad!r}"):
                decode_rle(bad)
""",
    ),
    Task(
        task_id="expr_eval",
        title="Arithmetic Expression Evaluator (No eval/ast)",
        difficulty="medium",
        category="parsing",
        prompt="""
Implement `eval_expr(expr: str, env: dict[str, int | float] | None = None) -> int | float`:

- **Do NOT use `eval`, `exec`, `compile`, or the `ast` module.**
- Supported literals: integers (`42`), decimals (`3.14`, `.5`, `5.`), scientific notation (`1e-3`, `2.5E2`).
  - Keep `int` type for pure integer literals and exact integer operations (`+`, `-`, `*`, `//`, `%`, `**` with non-negative int exponent); `/` always returns `float` (matching Python 3).
- Supported operators (standard Python 3 precedence & associativity):
  1. Parentheses `( ... )` and function calls `name(arg1, arg2, ...)`
  2. `**` (right-associative; binds tighter than unary `-` on the left, looser on the right! So `-2 ** 2 == -4`, `2 ** -1 == 0.5`, `2 ** 3 ** 2 == 512`)
  3. Unary `+`, `-` (right-associative: `--3 == 3`)
  4. `*`, `/`, `//`, `%` (left-associative)
  5. Binary `+`, `-` (left-associative)
- Supported variables: identifiers matching `[A-Za-z_][A-Za-z0-9_]*`, looked up in `env` (default `{}`).
- Supported built-in functions: `abs(x)`, `min(a, ...)`, `max(a, ...)`, `round(x)` or `round(x, ndigits)` (1 or 2 args). `min`/`max` require at least 2 args.
- Raise `ValueError` on syntax errors, empty input, trailing tokens, unknown variables/functions, wrong argument count, or division/modulo by zero.
""",
        tests="""
import inspect
import re
import unittest
import solution
from solution import eval_expr

class TestExprEval(unittest.TestCase):
    def test_no_forbidden_builtins(self):
        src = inspect.getsource(solution)
        self.assertIsNone(re.search(r"(?<!\\.)\\b(eval|exec|compile)\\s*\\(", src))
        self.assertIsNone(re.search(r"\\b(import\\s+ast|from\\s+ast)\\b", src))

    def test_precedence_and_types(self):
        self.assertEqual(eval_expr("2 + 3 * 4"), 14)
        self.assertIsInstance(eval_expr("2 + 3 * 4"), int)
        self.assertEqual(eval_expr("-2 ** 2"), -4)
        self.assertEqual(eval_expr("(-2) ** 2"), 4)
        self.assertEqual(eval_expr("2 ** 3 ** 2"), 512)
        self.assertAlmostEqual(eval_expr("2 ** -2"), 0.25)
        self.assertAlmostEqual(eval_expr("-2 ** -2"), -0.25)
        self.assertEqual(eval_expr("--+-3"), -3)
        self.assertEqual(eval_expr("7 // 2"), 3)
        self.assertEqual(eval_expr("7 % 4"), 3)
        self.assertEqual(eval_expr("6 / 2"), 3.0)
        self.assertIsInstance(eval_expr("6 / 2"), float)
        self.assertAlmostEqual(eval_expr(".5 + 5. + 1.5e2"), 155.5)

    def test_vars_and_funcs(self):
        env = {"x": -4, "y": 9, "pi": 3.14159}
        self.assertEqual(eval_expr("abs(x) + max(1, y, x)", env), 13)
        self.assertEqual(eval_expr("min(x, y)", env), -4)
        self.assertAlmostEqual(eval_expr("round(pi, 2)", env), 3.14)
        self.assertEqual(eval_expr("round(pi)", env), 3)

    def test_errors(self):
        for bad in ["", "   ", "1 +", "(1 + 2", "1 2", "unknown + 1", "1 / 0", "1 // 0", "1 % 0", "min(1)", "abs(1, 2)", "foo(1)", "round(1, 2, 3)", "1 + * 2"]:
            with self.assertRaises(ValueError, msg=bad):
                eval_expr(bad)
""",
    ),
    Task(
        task_id="glob_match",
        title="Path Glob Matcher with ** & Char Classes",
        difficulty="medium",
        category="dp",
        prompt="""
Implement `glob_match(pattern: str, path: str) -> bool`:

- `/` is the path separator.
- Inside a single path segment:
  - `*` matches zero or more characters EXCEPT `/`.
  - `?` matches any single character EXCEPT `/`.
  - `[...]` matches a single non-`/` character in the class:
    - Literal chars `[abc]`, ranges `[a-z]`, negation `[!a-z]` or `[^a-z]`.
    - `\\` inside or outside `[...]` escapes the next character (e.g. `\\*`, `\\?`, `\\[`).
    - If `[` is unclosed, treat it as a literal `[`.
  - Any other character matches itself literally.
- **Globstar (`**`):**
  - When a full path segment is literally `**` (split by `/`), it matches **zero or more** complete path segments (so `a/**/b` matches `a/b`, `a/x/b`, `a/x/y/b`; `**/b` matches `b` and `x/y/b`; `a/**` matches `a` and `a/x/y`).
  - Note: a segment like `a**b` (not standalone `**`) just acts as `a*b` within a single segment (cannot cross `/`).
- Must run in polynomial time (no exponential backtracking on patterns like `a*a*a*a*...*b`).
""",
        tests="""
import unittest
from solution import glob_match

class TestGlobMatch(unittest.TestCase):
    def test_single_segment(self):
        self.assertTrue(glob_match("*.py", "foo.py"))
        self.assertFalse(glob_match("*.py", "dir/foo.py"))
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "a/c"))
        self.assertTrue(glob_match("a**b", "axxxb"))
        self.assertFalse(glob_match("a**b", "a/b"))

    def test_globstar(self):
        self.assertTrue(glob_match("a/**/b", "a/b"))
        self.assertTrue(glob_match("a/**/b", "a/x/b"))
        self.assertTrue(glob_match("a/**/b", "a/x/y/z/b"))
        self.assertFalse(glob_match("a/**/b", "a/x/c"))
        self.assertTrue(glob_match("**/test_*.py", "test_a.py"))
        self.assertTrue(glob_match("**/test_*.py", "pkg/sub/test_a.py"))
        self.assertTrue(glob_match("src/**", "src"))
        self.assertTrue(glob_match("src/**", "src/a/b.py"))
        self.assertTrue(glob_match("**", "a/b/c"))
        self.assertTrue(glob_match("**", ""))

    def test_char_class_and_escape(self):
        self.assertTrue(glob_match("file[0-9].txt", "file7.txt"))
        self.assertFalse(glob_match("file[0-9].txt", "filea.txt"))
        self.assertTrue(glob_match("file[!0-9].txt", "filea.txt"))
        self.assertTrue(glob_match("file[^0-9].txt", "filea.txt"))
        self.assertFalse(glob_match("file[!0-9].txt", "file3.txt"))
        self.assertTrue(glob_match(r"a\\*b", "a*b"))
        self.assertFalse(glob_match(r"a\\*b", "axb"))
        self.assertTrue(glob_match("a[b", "a[b"))
        self.assertFalse(glob_match("[/]", "/"))

    def test_no_backtracking_blowup(self):
        pat = "*".join(["a"] * 25) + "*b"
        txt = "a" * 60 + "c"
        self.assertFalse(glob_match(pat, txt))
        self.assertTrue(glob_match(pat, "a" * 60 + "b"))
""",
    ),
    Task(
        task_id="cron_next",
        title="5-Field Vixie Cron Next-Run Calculator",
        difficulty="medium",
        category="calendar",
        prompt="""
Implement `next_cron(expr: str, after: datetime) -> datetime`:

- `expr` has 5 whitespace-separated fields: `minute hour day_of_month month day_of_week`.
  - Ranges: `minute` 0–59, `hour` 0–23, `day_of_month` 1–31, `month` 1–12, `day_of_week` 0–7 (both 0 and 7 mean Sunday; 1=Monday .. 6=Saturday).
  - Each field is a comma-separated list of items: `*`, `*/step`, `a`, `a-b`, `a-b/step` (and optionally `a/step` meaning `a-max/step`).
  - `step` must be a positive integer (`>= 1`).
  - Raise `ValueError` on wrong field count, out-of-range values, `a > b`, non-positive step, or invalid syntax.
- **Vixie cron day semantics:**
  - A day field is "unrestricted" if its raw text is `*` (note: `*/2` is restricted; `1-31` is restricted).
  - If BOTH `day_of_month` and `day_of_week` are restricted, a date matches if EITHER matches (OR).
  - Otherwise, both must match (AND).
- Return the earliest `datetime` (with `second=0, microsecond=0`, preserving `after.tzinfo`) that is **strictly after** `after` (so even if `after` has `second=30`, advance to at least the next minute).
- Must jump efficiently across months/days (do not iterate minute-by-minute across 4 years).
- If no matching date exists within 4 years (e.g. `0 0 31 2 *`), raise `ValueError`.
""",
        tests="""
import unittest
from datetime import datetime
from solution import next_cron

class TestCronNext(unittest.TestCase):
    def test_basic(self):
        dt = datetime(2026, 1, 1, 10, 15, 0)
        self.assertEqual(next_cron("*/15 * * * *", dt), datetime(2026, 1, 1, 10, 30))
        self.assertEqual(next_cron("15 10 * * *", datetime(2026, 1, 1, 10, 14, 59)), datetime(2026, 1, 1, 10, 15))
        self.assertEqual(next_cron("15 10 * * *", datetime(2026, 1, 1, 10, 15, 1)), datetime(2026, 1, 2, 10, 15))

    def test_dow_sunday_0_and_7(self):
        # 2026-01-01 is Thursday (dow=4). Sunday is 2026-01-04.
        dt = datetime(2026, 1, 1, 0, 0)
        self.assertEqual(next_cron("0 9 * * 0", dt), datetime(2026, 1, 4, 9, 0))
        self.assertEqual(next_cron("0 9 * * 7", dt), datetime(2026, 1, 4, 9, 0))
        self.assertEqual(next_cron("0 9 * * 5-7", dt), datetime(2026, 1, 2, 9, 0))
        self.assertEqual(next_cron("0 9 * * 5-7", datetime(2026, 1, 3, 9, 0)), datetime(2026, 1, 4, 9, 0))

    def test_vixie_or_semantics(self):
        # 2026-01-01 Thu: dom=15 (Thu) OR dow=1 (Mon Jan 5) -> Jan 5!
        dt = datetime(2026, 1, 1, 0, 0)
        self.assertEqual(next_cron("0 8 15 * 1", dt), datetime(2026, 1, 5, 8, 0))
        # dom=*/10 (1, 11, 21, 31) and dow=3 (Wed Jan 7) -> Jan 1 08:00
        self.assertEqual(next_cron("0 8 */10 * 3", dt), datetime(2026, 1, 1, 8, 0))

    def test_leap_year_and_impossible(self):
        self.assertEqual(next_cron("30 6 29 2 *", datetime(2025, 3, 1, 0, 0)), datetime(2028, 2, 29, 6, 30))
        with self.assertRaises(ValueError):
            next_cron("0 0 31 2 *", datetime(2026, 1, 1, 0, 0))
        with self.assertRaises(ValueError):
            next_cron("0 0 31 4 *", datetime(2026, 1, 1, 0, 0))

    def test_invalid_expr(self):
        for bad in ["* * * *", "* * * * * *", "60 * * * *", "0 24 * * *", "0 0 0 * *", "0 0 * 13 *", "0 0 * * 8", "*/0 * * * *", "5-2 * * * *"]:
            with self.assertRaises(ValueError, msg=bad):
                next_cron(bad, datetime(2026, 1, 1))
""",
    ),
    Task(
        task_id="topo_kahn_priority",
        title="Priority DAG Scheduler with K Workers",
        difficulty="medium",
        category="graphs",
        prompt="""
Implement `schedule_tasks(tasks: list[tuple[str, int, int]], deps: list[tuple[str, str]], k: int) -> tuple[int, dict[str, int]]`:

- Each entry in `tasks` is `(task_id, duration, priority)`:
  - `duration` is a non-negative integer (`0` means instant task: takes a slot and completes at the exact same timestamp, freeing dependencies immediately!).
  - Higher `priority` runs first. Ties break by smaller `task_id` lexicographically.
- Each entry in `deps` is `(before_id, after_id)` meaning `before_id` must finish (`start + duration <= after_start`) before `after_id` can start. Duplicate edges are allowed and ignored.
- `k` is the number of parallel workers (`k >= 1`; raise `ValueError` if `k < 1`).
- Discrete-event scheduling:
  - Start at `t = 0`.
  - Repeat:
    1. Complete all running tasks whose `end_time == t` (freeing workers and decrementing in-degrees of dependents).
    2. While there is a ready task AND a free worker, pop the highest-priority ready task (tie-break: lexicographically smallest `task_id`) and start it at `t`. If its `duration == 0`, it finishes immediately at `t` (freeing its worker and unblocking dependents, which may also start at `t`!).
    3. If no more tasks can start at `t`, advance `t` to the earliest `end_time` among currently running tasks.
- Return `(makespan, start_times)` where `makespan` is `max(start + duration)` (or `0` if `tasks` is empty) and `start_times` maps each `task_id` to its start time.
- Raise `ValueError` on duplicate `task_id`, negative duration, unknown `task_id` in `deps`, self-loop, or cycle.
""",
        tests="""
import unittest
from solution import schedule_tasks

class TestScheduler(unittest.TestCase):
    def test_empty_and_single(self):
        self.assertEqual(schedule_tasks([], [], 2), (0, {}))
        self.assertEqual(schedule_tasks([("a", 5, 1)], [], 1), (5, {"a": 0}))

    def test_priority_and_tiebreak(self):
        tasks = [("b", 3, 10), ("a", 3, 10), ("c", 2, 20)]
        mk, st = schedule_tasks(tasks, [], 1)
        self.assertEqual(mk, 8)
        self.assertEqual(st, {"c": 0, "a": 2, "b": 5})

    def test_parallel_dag(self):
        tasks = [("a", 2, 1), ("b", 4, 1), ("c", 3, 5), ("d", 1, 1)]
        deps = [("a", "c"), ("b", "d"), ("c", "d"), ("a", "c")]  # dup edge
        mk, st = schedule_tasks(tasks, deps, 2)
        self.assertEqual(st, {"a": 0, "b": 0, "c": 2, "d": 5})
        self.assertEqual(mk, 6)

    def test_zero_duration_chain(self):
        tasks = [("a", 0, 1), ("b", 0, 5), ("c", 3, 1), ("d", 2, 1)]
        deps = [("a", "b"), ("b", "c"), ("b", "d")]
        mk, st = schedule_tasks(tasks, deps, 1)
        self.assertEqual(st["a"], 0)
        self.assertEqual(st["b"], 0)
        self.assertEqual(st["c"], 0)
        self.assertEqual(st["d"], 3)
        self.assertEqual(mk, 5)

    def test_zero_duration_does_not_block_same_tick_worker(self):
        # k=1, a(0) finishes immediately and unblocks high-priority c(2) before low-priority b(4)?
        # At t=0: ready=[b(prio 1), a(prio 10)]. Pop a (dur 0) -> finishes -> ready=[b(1), c(20)]. Pop c!
        tasks = [("a", 0, 10), ("b", 4, 1), ("c", 2, 20)]
        mk, st = schedule_tasks(tasks, [("a", "c")], 1)
        self.assertEqual(st, {"a": 0, "c": 0, "b": 2})
        self.assertEqual(mk, 6)

    def test_errors(self):
        with self.assertRaises(ValueError):
            schedule_tasks([], [], 0)
        with self.assertRaises(ValueError):
            schedule_tasks([("a", 1, 1), ("a", 2, 1)], [], 1)
        with self.assertRaises(ValueError):
            schedule_tasks([("a", -1, 1)], [], 1)
        with self.assertRaises(ValueError):
            schedule_tasks([("a", 1, 1)], [("a", "z")], 1)
        with self.assertRaises(ValueError):
            schedule_tasks([("a", 1, 1), ("b", 1, 1)], [("a", "b"), ("b", "a")], 2)
        with self.assertRaises(ValueError):
            schedule_tasks([("a", 0, 1)], [("a", "a")], 1)
""",
    ),
]
