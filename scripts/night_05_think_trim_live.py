#!/usr/bin/env python3
"""shed job 5: Exp 10 — Live think-trim capture + analysis on real Qwen3-4B & Qwen3-8B traces (~35-50m)."""

import json
import sys
import time
from pathlib import Path

TT_ROOT = Path(__file__).resolve().parent.parent.parent / "think-trim"
sys.path.insert(0, str(TT_ROOT))

from think_trim.analyzer import analyze_records
from think_trim.capture import capture_prompts
from think_trim.loaders import load_paths
from think_trim.report import format_terminal, render_html, render_json, render_svg

PROMPTS = [
    {"task_id": "semver_prerelease", "prompt": "Write a concise Python function parse_semver(s) that validates MAJOR.MINOR.PATCH[-prerelease] with no leading zeros on numeric parts. Return only the code block."},
    {"task_id": "lru_ttl_design", "prompt": "Design an O(1) LRU cache with TTL expiry in Python using OrderedDict so expired entries are purged before live LRU eviction. Return only the code block."},
    {"task_id": "expr_precedence", "prompt": "Explain why -2 ** 2 evaluates to -4 in Python and write a 15-line recursive-descent parse_unary/parse_pow pair that matches Python precedence."},
    {"task_id": "roman_canonical", "prompt": "Write from_roman(s) in Python that strictly rejects non-canonical strings like 'IIII', 'VV', 'IL', and 'IC' using the re-encode check. Return only the code block."},
    {"task_id": "glob_dp_complexity", "prompt": "Write a polynomial-time glob_match(pattern, text) supporting * and ? without exponential backtracking on a*a*a*a*b. Return only the code block."},
    {"task_id": "interval_subtract", "prompt": "Write subtract_intervals(base, remove) on half-open [start, end) integer intervals in O((n+m) log(n+m)). Return only the code block."},
]

if __name__ == "__main__":
    out_dir = TT_ROOT / "runs" / "live_capture"
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = out_dir / "prompts.jsonl"
    prompts_path.write_text("\n".join(json.dumps(p) for p in PROMPTS) + "\n", encoding="utf-8")

    t0 = time.monotonic()
    written_files = []
    for model, fname in (
        ("hf.co/bartowski/Qwen_Qwen3-4B-GGUF:Q4_K_M", "qwen3_4b_traces.jsonl"),
        ("qwen3:8b", "qwen3_8b_traces.jsonl"),
    ):
        out_path = out_dir / fname
        if out_path.exists():
            out_path.unlink()
        print(f"=== Capturing {model} -> {out_path} ===", flush=True)
        for item in PROMPTS:
            if time.monotonic() - t0 > 45 * 60:
                print("Budget cap (45m) reached; stopping capture.", flush=True)
                break
            try:
                capture_prompts(
                    model=model,
                    prompts=[item],
                    out_path=out_path,
                    num_predict=4096,
                    timeout=300.0,
                    think=True,
                )
                print(f"  captured {model} / {item['task_id']}", flush=True)
            except Exception as exc:
                print(f"  ERROR {model} / {item['task_id']}: {exc}", flush=True)
        if out_path.exists():
            written_files.append(out_path)

    if written_files:
        records = load_paths(written_files)
        if records:
            agg = analyze_records(records)
            term = format_terminal(agg)
            print("\n" + term, flush=True)
            (out_dir / "report.txt").write_text(term + "\n", encoding="utf-8")
            (out_dir / "report.json").write_text(render_json(agg), encoding="utf-8")
            (out_dir / "waste_chart.svg").write_text(render_svg(agg), encoding="utf-8")
            (out_dir / "waste_report.html").write_text(render_html(agg), encoding="utf-8")
            sys.exit(0)
    print("No traces captured.", flush=True)
    sys.exit(1)
