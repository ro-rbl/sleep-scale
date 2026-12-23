from __future__ import annotations

import html
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .models import AttemptRecord, PhaseSpec, Task

PALETTE = [
    "#38bdf8",  # sky
    "#4ade80",  # green
    "#f59e0b",  # amber
    "#f472b6",  # pink
    "#a78bfa",  # violet
    "#fb7185",  # rose
    "#2dd4bf",  # teal
    "#facc15",  # yellow
]


@dataclass
class PhaseSummary:
    label: str
    model: str
    strategy: str
    max_attempts: int
    total_tasks: int
    attempted_tasks: int
    solved_tasks: int
    total_attempts: int
    total_seconds: float
    total_eval_tokens: int
    avg_tps: float
    median_solve_seconds: float | None
    median_solve_attempts: float | None
    truncated_count: int
    timeout_count: int
    client_error_count: int
    duplicate_count: int
    avg_best_test_pct: float
    solve_times: list[float]  # sorted cumulative_task_seconds for solved tasks
    solve_attempts: list[int]  # sorted attempt_index for solved tasks

    @property
    def solve_rate_total(self) -> float:
        return (self.solved_tasks / self.total_tasks * 100.0) if self.total_tasks else 0.0

    @property
    def solve_rate_attempted(self) -> float:
        return (self.solved_tasks / self.attempted_tasks * 100.0) if self.attempted_tasks else 0.0


def _order_labels(records: list[AttemptRecord], phases: Iterable[PhaseSpec] | None) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    if phases:
        for p in phases:
            if p.label not in seen:
                ordered.append(p.label)
                seen.add(p.label)
    for r in records:
        if r.strategy_label not in seen:
            ordered.append(r.strategy_label)
            seen.add(r.strategy_label)
    return ordered


def _dedupe_records(records: list[AttemptRecord]) -> list[AttemptRecord]:
    """Deduplicate by (strategy_label, task_id, attempt_index), keeping first occurrence."""
    seen: set[tuple[str, str, int]] = set()
    out: list[AttemptRecord] = []
    for r in records:
        key = (r.strategy_label, r.task_id, r.attempt_index)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def summarize(
    records: list[AttemptRecord],
    tasks: list[Task],
    phases: Iterable[PhaseSpec] | None = None,
) -> list[PhaseSummary]:
    records = _dedupe_records(records)
    by_label: dict[str, list[AttemptRecord]] = defaultdict(list)
    for r in records:
        by_label[r.strategy_label].append(r)

    total_tasks = len(tasks)
    summaries: list[PhaseSummary] = []

    for label in _order_labels(records, phases):
        recs = by_label.get(label, [])
        if not recs:
            continue
        first = recs[0]
        by_task: dict[str, list[AttemptRecord]] = defaultdict(list)
        for r in recs:
            by_task[r.task_id].append(r)

        solve_times: list[float] = []
        solve_attempts: list[int] = []
        best_fracs: list[float] = []
        for t_recs in by_task.values():
            t_recs_sorted = sorted(t_recs, key=lambda x: x.attempt_index)
            winner = next((x for x in t_recs_sorted if x.passed), None)
            if winner is not None:
                solve_times.append(winner.cumulative_task_seconds)
                solve_attempts.append(winner.attempt_index)
            best_f = max((x.tests_passed / x.tests_run if x.tests_run else 0.0) for x in t_recs_sorted)
            best_fracs.append(best_f)

        solve_times.sort()
        solve_attempts.sort()

        total_sec = sum(r.llm_wall_seconds + r.extra_wall_seconds + r.verify_wall_seconds for r in recs)
        total_tok = sum(r.eval_tokens + r.extra_eval_tokens for r in recs)
        tps_vals = [r.tokens_per_second for r in recs if r.tokens_per_second > 0]

        summaries.append(
            PhaseSummary(
                label=label,
                model=first.model,
                strategy=first.strategy,
                max_attempts=max(r.max_attempts for r in recs),
                total_tasks=total_tasks,
                attempted_tasks=len(by_task),
                solved_tasks=len(solve_times),
                total_attempts=len(recs),
                total_seconds=total_sec,
                total_eval_tokens=total_tok,
                avg_tps=statistics.mean(tps_vals) if tps_vals else 0.0,
                median_solve_seconds=statistics.median(solve_times) if solve_times else None,
                median_solve_attempts=statistics.median(solve_attempts) if solve_attempts else None,
                truncated_count=sum(1 for r in recs if r.done_reason == "length"),
                timeout_count=sum(1 for r in recs if r.timed_out),
                client_error_count=sum(1 for r in recs if r.client_error),
                duplicate_count=sum(1 for r in recs if r.duplicate_of_prior),
                avg_best_test_pct=(sum(best_fracs) / len(best_fracs) * 100.0) if best_fracs else 0.0,
                solve_times=solve_times,
                solve_attempts=solve_attempts,
            )
        )
    return summaries


def _render_step_svg(
    *,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    series: list[tuple[str, list[tuple[float, float]], str, bool]],
    x_max: float,
    y_max: float = 100.0,
    x_formatter=lambda v: f"{v:.0f}",
) -> str:
    """Render a crisp dark-mode step-line SVG chart using zero external libraries."""
    width, height = 860, 440
    ml, mr, mt, mb = 68, 220, 62, 58
    pw = width - ml - mr
    ph = height - mt - mb
    x_max = max(x_max, 1.0)
    y_max = max(y_max, 1.0)

    def sx(x: float) -> float:
        return ml + (max(0.0, min(x, x_max)) / x_max) * pw

    def sy(y: float) -> float:
        return mt + ph - (max(0.0, min(y, y_max)) / y_max) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="background:#0f172a;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,monospace;border-radius:10px;">',
        f'<text x="{ml}" y="28" fill="#f8fafc" font-size="16" font-weight="700">{html.escape(title)}</text>',
        f'<text x="{ml}" y="47" fill="#94a3b8" font-size="11.5">{html.escape(subtitle)}</text>',
    ]

    # Horizontal gridlines
    for tick in (0, 20, 40, 60, 80, 100):
        yy = sy(tick)
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{ml-10}" y="{yy+4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{tick}%</text>')

    # Vertical gridlines (5 ticks)
    for i in range(6):
        val = (x_max * i) / 5.0
        xx = sx(val)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt+ph+20}" fill="#94a3b8" font-size="11" text-anchor="middle">{html.escape(x_formatter(val))}</text>')

    # Axes
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#475569" stroke-width="1.5"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#475569" stroke-width="1.5"/>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{height-16}" fill="#cbd5e1" font-size="12" text-anchor="middle">{html.escape(x_label)}</text>')
    parts.append(
        f'<text x="20" y="{mt+ph/2:.1f}" fill="#cbd5e1" font-size="12" text-anchor="middle" '
        f'transform="rotate(-90 20 {mt+ph/2:.1f})">{html.escape(y_label)}</text>'
    )

    # Series polylines (step-after)
    for label, pts, color, dashed in series:
        if not pts:
            continue
        if dashed:
            y_val = pts[-1][1]
            yy = sy(y_val)
            parts.append(
                f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" '
                f'stroke="{color}" stroke-width="2" stroke-dasharray="6,5" opacity="0.85"/>'
            )
            continue
        step_pts: list[tuple[float, float]] = [(0.0, 0.0)]
        cur_y = 0.0
        for x, y in sorted(pts):
            step_pts.append((x, cur_y))
            step_pts.append((x, y))
            cur_y = y
        step_pts.append((x_max, cur_y))
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in step_pts)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{d}"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.2" fill="{color}"/>')

    # Legend
    lx = ml + pw + 18
    ly = mt + 10
    parts.append(f'<text x="{lx}" y="{ly}" fill="#cbd5e1" font-size="11.5" font-weight="700">Strategy (final)</text>')
    for idx, (label, pts, color, dashed) in enumerate(series):
        yy = ly + 22 + idx * 24
        dash_attr = ' stroke-dasharray="5,4"' if dashed else ""
        parts.append(f'<line x1="{lx}" y1="{yy-4}" x2="{lx+20}" y2="{yy-4}" stroke="{color}" stroke-width="2.6"{dash_attr}/>')
        final_y = pts[-1][1] if pts else 0.0
        text = f"{label[:20]} ({final_y:.0f}%)"
        parts.append(f'<text x="{lx+26}" y="{yy}" fill="#e2e8f0" font-size="10.8">{html.escape(text)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _fmt_duration(sec: float) -> str:
    if sec < 60:
        return f"{sec:.0f}s"
    return f"{sec/60:.1f}m"


def _fmt_opt(val: float | None, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.1f}{suffix}"


def _build_terminal_summary(summaries: list[PhaseSummary]) -> str:
    header = (
        f"{'Phase':<24} {'Solved':>9} {'Rate':>7} {'Best%':>6} {'Tries':>6} "
        f"{'Dups':>5} {'Med s':>7} {'Med #':>6} {'Time':>7} {'Tok/s':>6} {'Trunc':>5}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for s in summaries:
        solved_str = f"{s.solved_tasks}/{s.attempted_tasks}"
        if s.attempted_tasks < s.total_tasks:
            solved_str += "*"
        lines.append(
            f"{s.label:<24} {solved_str:>9} {s.solve_rate_attempted:6.1f}% {s.avg_best_test_pct:5.1f}% {s.total_attempts:>6} "
            f"{s.duplicate_count:>5} {_fmt_opt(s.median_solve_seconds):>7} {_fmt_opt(s.median_solve_attempts):>6} "
            f"{_fmt_duration(s.total_seconds):>7} {s.avg_tps:5.1f} {s.truncated_count:>5}"
        )
    if any(s.attempted_tasks < s.total_tasks for s in summaries):
        lines.append("* partial phase (stopped by phase/global budget)")
    return "\n".join(lines)


def _md_esc(text: str) -> str:
    return text.replace("|", "\\|")


def _build_task_matrix_md(
    records: list[AttemptRecord],
    tasks: list[Task],
    summaries: list[PhaseSummary],
) -> str:
    labels = [s.label for s in summaries]
    lookup: dict[tuple[str, str], list[AttemptRecord]] = defaultdict(list)
    for r in records:
        lookup[(r.strategy_label, r.task_id)].append(r)

    cols = ["Task", "Tier"] + [_md_esc(lbl) for lbl in labels]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join([":---"] * 2 + [":---:"] * len(labels)) + " |",
    ]
    for t in tasks:
        row = [f"`{t.task_id}`", t.difficulty]
        for lbl in labels:
            recs = sorted(lookup.get((lbl, t.task_id), []), key=lambda r: r.attempt_index)
            if not recs:
                row.append("·")
                continue
            win = next((r for r in recs if r.passed), None)
            if win is not None:
                row.append(f"PASS #{win.attempt_index} ({win.cumulative_task_seconds:.0f}s)")
            else:
                last = recs[-1]
                row.append(f"FAIL ({last.tests_passed}/{last.tests_run})")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def generate_all_reports(
    records: list[AttemptRecord],
    tasks: list[Task],
    out_dir: Path,
    phases: Iterable[PhaseSpec] | None = None,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _dedupe_records(records)
    summaries = summarize(records, tasks, phases=phases)
    term_summary = _build_terminal_summary(summaries)

    # Build time-scaling SVG
    all_times = [t for s in summaries for t in s.solve_times]
    max_time = max(all_times) * 1.1 if all_times else 60.0
    time_series: list[tuple[str, list[tuple[float, float]], str, bool]] = []
    for idx, s in enumerate(summaries):
        color = PALETTE[idx % len(PALETTE)]
        denom = max(1, s.total_tasks)
        is_baseline = s.strategy == "oneshot"
        pts: list[tuple[float, float]] = []
        for k, t_sec in enumerate(s.solve_times, start=1):
            pts.append((t_sec, k / denom * 100.0))
        if not pts and is_baseline:
            pts = [(0.0, 0.0)]
        time_series.append((s.label, pts, color, is_baseline))

    chart_time_svg = _render_step_svg(
        title="Sleep-Time Scaling: Pass Rate vs. Compute Time per Task",
        subtitle=f"Cumulative % of {len(tasks)} tasks solved within T seconds (dashed = 1-shot baselines)",
        x_label="Cumulative compute time per task (seconds)",
        y_label="Tasks solved (% of suite)",
        series=time_series,
        x_max=max_time,
        x_formatter=_fmt_duration,
    )
    (out_dir / "chart_time.svg").write_text(chart_time_svg, encoding="utf-8")

    # Build attempts-scaling SVG
    max_k = max((s.max_attempts for s in summaries), default=1)
    att_series: list[tuple[str, list[tuple[float, float]], str, bool]] = []
    for idx, s in enumerate(summaries):
        color = PALETTE[idx % len(PALETTE)]
        denom = max(1, s.total_tasks)
        is_baseline = s.strategy == "oneshot"
        pts = []
        for k in range(1, max(2, s.max_attempts + 1)):
            count = sum(1 for a in s.solve_attempts if a <= k)
            pts.append((float(k), count / denom * 100.0))
        att_series.append((s.label, pts, color, is_baseline))

    chart_att_svg = _render_step_svg(
        title="Sleep-Time Scaling: Pass Rate vs. Max Attempts",
        subtitle=f"Cumulative % of {len(tasks)} tasks solved within K attempts (dashed = 1-shot baselines)",
        x_label="Max attempts per task (K)",
        y_label="Tasks solved (% of suite)",
        series=att_series,
        x_max=float(max(2, max_k)),
        x_formatter=lambda v: f"{v:.0f}",
    )
    (out_dir / "chart_attempts.svg").write_text(chart_att_svg, encoding="utf-8")

    # Markdown report
    md_lines = [
        "# Sleep-Time Scaling Report",
        "",
        f"Suite size: **{len(tasks)}** tasks | Total logged attempts: **{len(records)}**",
        "",
        "## Summary",
        "",
        "| Phase | Model | Solved (attempted) | Pass Rate (attempted) | Avg Best Test % | Pass Rate (suite) | Attempts | Dups | Median Solve Time | Median Tries | Total Time | Eval Tokens | Avg Tok/s | Truncated | Timeouts |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        md_lines.append(
            f"| {_md_esc(s.label)} | `{s.model}` | {s.solved_tasks}/{s.attempted_tasks} | "
            f"{s.solve_rate_attempted:.1f}% | {s.avg_best_test_pct:.1f}% | {s.solve_rate_total:.1f}% | {s.total_attempts} | {s.duplicate_count} | "
            f"{_fmt_opt(s.median_solve_seconds, 's')} | {_fmt_opt(s.median_solve_attempts)} | "
            f"{_fmt_duration(s.total_seconds)} | {s.total_eval_tokens:,} | {s.avg_tps:.1f} | "
            f"{s.truncated_count} | {s.timeout_count} |"
        )

    md_lines.extend([
        "",
        "## Charts",
        "",
        "![Pass Rate vs Compute Time](./chart_time.svg)",
        "",
        "![Pass Rate vs Max Attempts](./chart_attempts.svg)",
        "",
        "## Per-Task Matrix",
        "",
        _build_task_matrix_md(records, tasks, summaries),
        "",
    ])
    report_md = "\n".join(md_lines)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")

    # Standalone dark HTML dashboard
    rows_html = []
    for s in summaries:
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(s.label)}</strong></td>"
            f"<td><code>{html.escape(s.model)}</code></td>"
            f"<td>{s.solved_tasks}/{s.attempted_tasks}</td>"
            f"<td>{s.solve_rate_attempted:.1f}%</td>"
            f"<td>{s.avg_best_test_pct:.1f}%</td>"
            f"<td>{s.solve_rate_total:.1f}%</td>"
            f"<td>{s.total_attempts}</td>"
            f"<td>{s.duplicate_count}</td>"
            f"<td>{_fmt_opt(s.median_solve_seconds, 's')}</td>"
            f"<td>{_fmt_opt(s.median_solve_attempts)}</td>"
            f"<td>{_fmt_duration(s.total_seconds)}</td>"
            f"<td>{s.avg_tps:.1f}</td>"
            f"<td>{s.truncated_count}</td>"
            "</tr>"
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>sleep-scale Report</title>
<style>
  body {{ background:#020617; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif; max-width:1040px; margin:32px auto; padding:0 20px; }}
  h1, h2 {{ color:#f8fafc; }}
  .meta {{ color:#94a3b8; margin-bottom:20px; }}
  table {{ width:100%; border-collapse:collapse; margin:16px 0 28px; font-size:13.5px; }}
  th, td {{ border-bottom:1px solid #1e293b; padding:9px 10px; text-align:left; }}
  th {{ color:#94a3b8; font-weight:600; background:#0f172a; }}
  code {{ color:#38bdf8; font-size:12px; }}
  .chart {{ margin:20px 0; }}
  .chart svg {{ width:100%; height:auto; display:block; }}
</style>
</head>
<body>
  <h1>Sleep-Time Scaling Report</h1>
  <div class="meta">Suite: {len(tasks)} tasks &middot; Total attempts logged: {len(records)}</div>
  <table>
    <thead>
      <tr><th>Phase</th><th>Model</th><th>Solved</th><th>Rate (att.)</th><th>Best Test %</th><th>Rate (suite)</th><th>Tries</th><th>Dups</th><th>Med Time</th><th>Med Tries</th><th>Total Time</th><th>Tok/s</th><th>Trunc</th></tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
  <div class="chart">{chart_time_svg}</div>
  <div class="chart">{chart_att_svg}</div>
</body>
</html>
"""
    (out_dir / "report.html").write_text(html_doc, encoding="utf-8")

    return {
        "summaries": summaries,
        "terminal_summary": term_summary,
        "report_md": str(out_dir / "report.md"),
        "report_html": str(out_dir / "report.html"),
        "chart_time_svg": str(out_dir / "chart_time.svg"),
        "chart_attempts_svg": str(out_dir / "chart_attempts.svg"),
    }
