#!/usr/bin/env python3
"""Render context-curve SVG charts from committed JSON data.

Stdlib only. Reads docs/artifacts/curve-data.json and writes:
  - docs/curve-success.svg
  - docs/curve-prompt-tokens.svg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("desk", "transcript", "digest", "rag")
COLORS = {
    "desk": "#5cbcaf",
    "transcript": "#e0a458",
    "digest": "#8aa7ff",
    "rag": "#d8737f",
}


def _num(value):
    return value if isinstance(value, (int, float)) else None


def _avg(values):
    vals = [v for v in values if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def _success_by_window(data: dict, arm: str, window: int):
    window_data = data.get("summary", {}).get("arms", {}).get(arm, {}).get(str(window), {})
    eps = window_data.get("episodes", {}) or {}
    return _avg([(e.get("passed") / e.get("total")) if e.get("total") else None
                 for e in eps.values()])


def _prompt_by_episode(data: dict, arm: str, episode: int):
    arms = data.get("summary", {}).get("arms", {}).get(arm, {}) or {}
    vals = []
    for window_data in arms.values():
        ep = (window_data.get("episodes", {}) or {}).get(str(episode), {})
        vals.append(_num(ep.get("prompt_tokens_actual_avg")))
    return _avg(vals)


def _categories(data: dict, key: str, default):
    vals = data.get(key) or default
    return [int(v) for v in vals]


def _svg(width: int, height: int, title: str, subtitle: str, x_label: str,
         y_label: str, xs: list, series: dict, y_max=None, y_format="number"):
    left, right, top, bottom = 78, 34, 72, 72
    plot_w = width - left - right
    plot_h = height - top - bottom
    if y_max is None:
        vals = [v for s in series.values() for v in s if isinstance(v, (int, float))]
        y_max = max(vals) if vals else 1
    y_max = max(y_max, 1)
    n = max(1, len(xs) - 1)

    def x(i):
        return left + (plot_w * i / n)

    def y(v):
        if v is None:
            return None
        return top + plot_h - (plot_h * max(0, min(1, float(v) / y_max)))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{title}">',
        '<rect width="100%" height="100%" fill="#0b0f10"/>',
        f'<text x="{left}" y="30" fill="#e8eeec" font-family="system-ui,sans-serif" font-size="20" font-weight="650">{title}</text>',
        f'<text x="{left}" y="52" fill="#a3b3af" font-family="system-ui,sans-serif" font-size="13">{subtitle}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#263033" stroke-width="1"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#263033" stroke-width="1"/>',
    ]
    for i in range(5):
        yy = top + plot_h * i / 4
        val = y_max * (4 - i) / 4
        label = f"{val:.2f}" if y_format == "ratio" else f"{val:.0f}"
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+plot_w}" y2="{yy:.1f}" stroke="#151d20" stroke-width="1"/>')
        parts.append(f'<text x="{left-10}" y="{yy+4:.1f}" text-anchor="end" fill="#7a8782" font-family="ui-monospace,monospace" font-size="11">{label}</text>')
    for i, cat in enumerate(xs):
        xx = x(i)
        parts.append(f'<line x1="{xx:.1f}" y1="{top+plot_h}" x2="{xx:.1f}" y2="{top+plot_h+6}" stroke="#263033"/>')
        parts.append(f'<text x="{xx:.1f}" y="{top+plot_h+24}" text-anchor="middle" fill="#7a8782" font-family="ui-monospace,monospace" font-size="11">{cat}</text>')
    parts.append(f'<text x="{left+plot_w/2:.1f}" y="{height-22}" text-anchor="middle" fill="#a3b3af" font-family="system-ui,sans-serif" font-size="13">{x_label}</text>')
    parts.append(f'<text x="18" y="{top+plot_h/2:.1f}" transform="rotate(-90 18 {top+plot_h/2:.1f})" text-anchor="middle" fill="#a3b3af" font-family="system-ui,sans-serif" font-size="13">{y_label}</text>')

    legend_x = left + 12
    legend_y = top + 18
    for idx, (arm, values) in enumerate(series.items()):
        color = COLORS.get(arm, "#e8eeec")
        pts = [(i, v) for i, v in enumerate(values) if isinstance(v, (int, float))]
        if pts:
            path = " ".join(f"{'M' if j == 0 else 'L'}{x(i):.1f},{y(v):.1f}" for j, (i, v) in enumerate(pts))
            parts.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>')
            for i, v in pts:
                parts.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="3.5" fill="{color}"/>')
        parts.append(f'<line x1="{legend_x}" y1="{legend_y + idx*20 - 4}" x2="{legend_x+18}" y2="{legend_y + idx*20 - 4}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x+26}" y="{legend_y + idx*20}" fill="#a3b3af" font-family="system-ui,sans-serif" font-size="12">{arm}</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def render(data: dict) -> tuple[str, str]:
    windows = _categories(data, "windows", [16384, 8192, 4096, 2048, 1024, 512])
    episodes = _categories(data, "episode_lengths", [10, 100, 1000])
    success_series = {arm: [_success_by_window(data, arm, w) for w in windows]
                      for arm in ARMS}
    prompt_series = {arm: [_prompt_by_episode(data, arm, e) for e in episodes]
                     for arm in ARMS}
    seed = data.get("seed", "unknown")
    commit = data.get("git_commit", "unknown")
    lane = data.get("lane", "engine")
    success_svg = _svg(
        980, 560,
        "Task success by model window",
        f"seed {seed} · {lane} · commit {commit[:12]}",
        "window tokens", "success rate", windows, success_series,
        y_max=1.0, y_format="ratio")
    prompt_svg = _svg(
        980, 560,
        "Actual prompt tokens by episode length",
        f"seed {seed} · {lane} · commit {commit[:12]}",
        "episode turns", "average actual prompt tokens", episodes, prompt_series,
        y_max=None, y_format="number")
    return success_svg, prompt_svg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "docs" / "artifacts" / "curve-data.json")
    ap.add_argument("--success-out", type=Path, default=ROOT / "docs" / "curve-success.svg")
    ap.add_argument("--prompt-out", type=Path, default=ROOT / "docs" / "curve-prompt-tokens.svg")
    a = ap.parse_args()
    data = json.loads(a.data.read_text(encoding="utf-8"))
    success_svg, prompt_svg = render(data)
    a.success_out.write_text(success_svg + "\n", encoding="utf-8")
    a.prompt_out.write_text(prompt_svg + "\n", encoding="utf-8")
    print(json.dumps({
        "data": str(a.data),
        "success_out": str(a.success_out),
        "prompt_out": str(a.prompt_out),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
