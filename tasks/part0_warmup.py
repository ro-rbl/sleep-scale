from __future__ import annotations

from sleep_scale.models import Task

TASKS_PART0: list[Task] = [
    Task(
        task_id="slugify_unique",
        title="Unicode Slugifier & Collision Deduplicator",
        difficulty="easy",
        category="strings",
        prompt="""
Implement two functions in Python:

1. `slugify(text: str) -> str`
   - Normalize `text` with Unicode NFKD and strip combining marks (so `"Café"` -> `"cafe"`, `"naïve"` -> `"naive"`).
   - Lowercase the result.
   - Replace any contiguous run of characters outside `[a-z0-9]` with a single `"-"` (ASCII hyphen).
   - Strip leading and trailing `"-"`.
   - If the result is empty, return `"item"`.

2. `dedupe_slugs(titles: list[str]) -> list[str]`
   - Convert each title with `slugify` in order.
   - If a slug has not been emitted yet, emit it as-is.
   - If a slug `base` has already been emitted, emit `f"{base}-{n}"` using the smallest integer `n >= 2` that has NOT been emitted yet.
   - Example: `["a", "a", "a-2"]` -> `["a", "a-2", "a-2-2"]`.
   - Example: `["a-2", "a", "a"]` -> `["a-2", "a", "a-3"]`.
""",
        tests=r"""
import unittest
from solution import slugify, dedupe_slugs

class TestSlugify(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(slugify("Hello, World!"), "hello-world")
        self.assertEqual(slugify("  Café   &  Naïve Résumé  "), "cafe-naive-resume")
        self.assertEqual(slugify("foo__bar--baz"), "foo-bar-baz")
        self.assertEqual(slugify("!!!   "), "item")
        self.assertEqual(slugify(""), "item")
        self.assertEqual(slugify("Python 3.14"), "python-3-14")

    def test_dedupe(self):
        self.assertEqual(dedupe_slugs(["a", "a", "a"]), ["a", "a-2", "a-3"])
        self.assertEqual(dedupe_slugs(["a", "a", "a-2"]), ["a", "a-2", "a-2-2"])
        self.assertEqual(dedupe_slugs(["a-2", "a", "a"]), ["a-2", "a", "a-3"])
        self.assertEqual(dedupe_slugs(["", "!!!", "Item"]), ["item", "item-2", "item-3"])
        self.assertEqual(dedupe_slugs([]), [])
""",
    ),
    Task(
        task_id="roman_codec",
        title="Strict Canonical Roman Numeral Codec",
        difficulty="easy",
        category="encoding",
        prompt="""
Implement two functions in Python:

1. `to_roman(n: int) -> str`
   - Convert integer `n` in `1 <= n <= 3999` to uppercase canonical Roman numerals (standard subtractive notation: `M`, `CM`, `D`, `CD`, `C`, `XC`, `L`, `XL`, `X`, `IX`, `V`, `IV`, `I`).
   - Raise `ValueError` if `n` is a `bool`, not an `int`, or outside `1..3999`.

2. `from_roman(s: str) -> int`
   - Parse a **strictly canonical, uppercase** Roman numeral string and return its integer value (`1..3999`).
   - Raise `ValueError` on empty strings, whitespace, lowercase letters, unknown characters, or ANY non-canonical form (e.g. `"IIII"`, `"VV"`, `"XXXX"`, `"IC"`, `"IL"`, `"IIV"`, `"VX"`, `"IM"`, `"MMMM"`).
""",
        tests=r"""
import unittest
from solution import to_roman, from_roman

class TestRoman(unittest.TestCase):
    def test_known_values(self):
        pairs = [
            (1, "I"), (4, "IV"), (9, "IX"), (14, "XIV"), (40, "XL"),
            (42, "XLII"), (90, "XC"), (99, "XCIX"), (400, "CD"),
            (944, "CMXLIV"), (1994, "MCMXCIV"), (2026, "MMXXVI"), (3999, "MMMCMXCIX"),
        ]
        for n, r in pairs:
            self.assertEqual(to_roman(n), r)
            self.assertEqual(from_roman(r), n)

    def test_full_roundtrip(self):
        for n in range(1, 4000):
            self.assertEqual(from_roman(to_roman(n)), n)

    def test_invalid(self):
        for bad_n in [0, -1, 4000, True, False, 3.5]:
            with self.assertRaises(ValueError, msg=repr(bad_n)):
                to_roman(bad_n)
        for bad_s in ["", "iv", " IV", "IV ", "IIII", "VV", "XXXX", "LL", "CCCC", "DD", "MMMM", "IC", "IL", "IIV", "VX", "IM", "ABC", "IXI"]:
            with self.assertRaises(ValueError, msg=repr(bad_s)):
                from_roman(bad_s)
""",
    ),
    Task(
        task_id="flatten_json",
        title="Nested Dict Flatten & Unflatten",
        difficulty="easy",
        category="data-structures",
        prompt="""
Implement two functions in Python:

1. `flatten_dict(data: dict, sep: str = ".") -> dict`
   - Recursively flatten nested `dict` keys joined by `sep`.
   - Keep non-`dict` values (including `list`, `int`, `float`, `str`, `bool`, `None`) as-is without flattening lists.
   - An empty nested dict `{}` at key path `p` stays as `p: {}` (and `flatten_dict({})` returns `{}`).
   - Raise `ValueError` if any key is not a `str` or contains `sep`.

2. `unflatten_dict(flat: dict, sep: str = ".") -> dict`
   - Invert `flatten_dict`, splitting each string key on `sep` to reconstruct nested dicts.
   - Empty input `{}` returns `{}`.
   - Raise `ValueError` if:
     - any key is not a `str`, is empty `""`, or has an empty segment (e.g. `"a..b"`, `".a"`, `"a."`)
     - two keys conflict (e.g. `{"a": 1, "a.b": 2}` where `"a"` is both a scalar and a nested dict, or `{"a.b": 2, "a": 1}`).
""",
        tests=r"""
import unittest
from solution import flatten_dict, unflatten_dict

class TestFlattenDict(unittest.TestCase):
    def test_flatten_and_unflatten(self):
        cases = [
            {},
            {"a": 1, "b": "hi", "c": None, "d": [1, 2, {"x": 3}]},
            {"a": {"b": {"c": 42}}, "e": {}},
            {"user": {"name": "Ro", "tags": []}, "active": True},
        ]
        for d in cases:
            flat = flatten_dict(d)
            self.assertEqual(unflatten_dict(flat), d, msg=f"{d} -> {flat}")

        self.assertEqual(flatten_dict({"a": {"b": 1}, "c": {}}, sep="/"), {"a/b": 1, "c": {}})
        self.assertEqual(unflatten_dict({"a/b": 1, "c": {}}, sep="/"), {"a": {"b": 1}, "c": {}})

    def test_errors(self):
        with self.assertRaises(ValueError):
            flatten_dict({"a.b": 1})
        with self.assertRaises(ValueError):
            flatten_dict({1: "x"})
        for bad in [{"": 1}, {".a": 1}, {"a.": 1}, {"a..b": 1}, {"a": 1, "a.b": 2}, {"a.b": 2, "a": 1}, {"a": [1], "a.b": 2}]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                unflatten_dict(bad)
""",
    ),
    Task(
        task_id="csv_lite",
        title="Strict RFC-4180 CSV Parser (No csv module)",
        difficulty="easy",
        category="parsing",
        prompt="""
Implement `parse_csv(text: str) -> list[list[str]]` **without importing the `csv` module**:

- Handle both `\\r\\n` and `\\n` line endings (ignore a single trailing newline at EOF if present; empty string `""` returns `[]`).
- Fields are separated by `","`.
- Unquoted fields: any characters except `","`, `"\\r"`, `"\\n"`, and `'"'`. Raise `ValueError` if a `'"'` appears inside an unquoted field (e.g. `a"b,c`).
- Quoted fields: enclosed in `'"'`.
  - Inside quotes, commas, `\\r`, and `\\n` are literal characters (part of the field, preserving `\\n` and `\\r\\n`).
  - A doubled quote `""` inside a quoted field decodes to a single `'"'`.
  - Immediately after the closing `'"'`, the next character MUST be `","`, `"\\r"`, `"\\n"`, or EOF (raise `ValueError` otherwise, e.g. `"abc"x`).
  - Raise `ValueError` on an unclosed quote at EOF.
- Empty fields are preserved (e.g. `a,,c` -> `[["a", "", "c"]]`, `,` -> `[["", ""]]`, `""` -> `[[""]]`).
""",
        tests=r'''
import inspect
import unittest
import solution
from solution import parse_csv

class TestCsvLite(unittest.TestCase):
    def test_no_csv_import(self):
        src = inspect.getsource(solution)
        for line in src.splitlines():
            s = line.strip()
            self.assertFalse(s.startswith("import csv") or s.startswith("from csv "))

    def test_basic_and_quotes(self):
        self.assertEqual(parse_csv(""), [])
        self.assertEqual(parse_csv("a,b,c"), [["a", "b", "c"]])
        self.assertEqual(parse_csv("a,b,c\n1,2,3\n"), [["a", "b", "c"], ["1", "2", "3"]])
        self.assertEqual(parse_csv("a,b\r\n1,2\r\n"), [["a", "b"], ["1", "2"]])
        self.assertEqual(parse_csv('a,"b,c",d'), [["a", "b,c", "d"]])
        self.assertEqual(parse_csv('"he said ""hi""",x'), [['he said "hi"', "x"]])
        self.assertEqual(parse_csv('"line1\nline2",ok'), [["line1\nline2", "ok"]])
        self.assertEqual(parse_csv('""'), [[""]])
        self.assertEqual(parse_csv("a,,c"), [["a", "", "c"]])
        self.assertEqual(parse_csv(","), [["", ""]])

    def test_invalid(self):
        for bad in ['"unclosed', 'a,"unclosed', 'a"b,c', '"abc"x,d', '"a""b" "c"']:
            with self.assertRaises(ValueError, msg=repr(bad)):
                parse_csv(bad)
''',
    ),
]
