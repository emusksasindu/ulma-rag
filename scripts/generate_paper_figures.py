"""Generate publication-ready vector SVG paper figures from ULMA-RAG benchmark JSON.

Zero external plotting dependencies (no matplotlib required) — emits clean,
vector-sharp SVG charts directly from ``benchmarks/run_eval.py`` JSON reports.

Usage:
    python scripts/generate_paper_figures.py --input eval_report.json --out-dir paper/figures
    python scripts/generate_paper_figures.py --out-dir paper/figures
"""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import sys
from typing import Any

# Ensure repository root is importable when invoked as `python scripts/generate_paper_figures.py`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


_FONT_FAMILY = (
    'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
)
_COLOR_BASELINE = "#4C72B0"
_COLOR_ULMA = "#009E73"
_COLOR_ACCENT = "#D55E00"
_COLOR_TEXT = "#1F2937"
_COLOR_MUTED = "#6B7280"
_COLOR_GRID = "#E5E7EB"
_COLOR_BG = "#FFFFFF"
_COLOR_PANEL = "#F9FAFB"


def _safe_float(mapping: dict[str, Any], key: str, default: float = 0.0) -> float:
    """Safely extract a non-negative finite float from a dict."""
    raw = mapping.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if value < 0.0:
        return 0.0
    else:
        return value


def _format_speedup(baseline: float, ulma: float) -> str:
    """Format speedup or delta badge text between baseline and ULMA measurements."""
    if ulma <= 0.0 or baseline <= 0.0:
        return "N/A"
    elif baseline >= ulma:
        return f"{baseline / ulma:.2f}x faster"
    else:
        return f"{ulma / baseline:.2f}x slower"


def render_ttft_e2e_svg(report: dict[str, Any]) -> str:
    """Render Baseline Text RAG vs ULMA-RAG TTFT and E2E latency grouped bar chart SVG."""
    comparison = report.get("comparison", {})
    if not isinstance(comparison, dict):
        comparison = {}

    baseline_ttft = _safe_float(comparison, "baseline_ttft_ms", 0.0)
    ulma_ttft = _safe_float(comparison, "ulma_ttft_ms", 0.0)
    baseline_e2e = _safe_float(comparison, "baseline_e2e_ms", 0.0)
    ulma_e2e = _safe_float(comparison, "ulma_e2e_ms", 0.0)

    width = 760
    height = 440
    plot_left = 84
    plot_top = 88
    plot_width = 620
    plot_height = 256
    plot_bottom = plot_top + plot_height

    max_val = max(baseline_ttft, ulma_ttft, baseline_e2e, ulma_e2e, 1.0)
    y_max = max_val * 1.22

    def y_pos(val: float) -> float:
        return plot_bottom - (val / y_max) * plot_height

    groups = [
        ("Time to First Token (TTFT)", baseline_ttft, ulma_ttft),
        ("End-to-End Latency (E2E)", baseline_e2e, ulma_e2e),
    ]
    group_centers = [plot_left + plot_width * 0.27, plot_left + plot_width * 0.73]
    bar_width = 72
    bar_gap = 18

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="Baseline Text RAG vs ULMA-RAG TTFT and E2E Latency Comparison">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{_COLOR_BG}" rx="8"/>',
        f'  <rect x="{plot_left}" y="{plot_top}" width="{plot_width}" '
        f'height="{plot_height}" fill="{_COLOR_PANEL}" rx="4"/>',
        f'  <text x="{width / 2:.1f}" y="34" text-anchor="middle" '
        f'font-family="{escape(_FONT_FAMILY)}" font-size="18" font-weight="700" '
        f'fill="{_COLOR_TEXT}">Baseline Text RAG vs. ULMA-RAG: TTFT &amp; E2E Latency</text>',
        f'  <text x="{width / 2:.1f}" y="56" text-anchor="middle" '
        f'font-family="{escape(_FONT_FAMILY)}" font-size="12" fill="{_COLOR_MUTED}">'
        f'Lower is better (milliseconds) — Benchmark: '
        f'{escape(str(report.get("benchmark_type", "synthetic")))}</text>',
    ]

    # Horizontal gridlines and Y-axis ticks (5 ticks)
    num_ticks = 5
    for idx in range(num_ticks + 1):
        val = (y_max * idx) / num_ticks
        y = y_pos(val)
        lines.append(
            f'  <line x1="{plot_left}" y1="{y:.2f}" x2="{plot_left + plot_width}" '
            f'y2="{y:.2f}" stroke="{_COLOR_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{plot_left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="11" fill="{_COLOR_MUTED}">'
            f"{val:.1f}</text>"
        )

    # Y-axis label
    lines.append(
        f'  <text x="24" y="{plot_top + plot_height / 2:.1f}" text-anchor="middle" '
        f'font-family="{escape(_FONT_FAMILY)}" font-size="12" font-weight="600" '
        f'fill="{_COLOR_TEXT}" transform="rotate(-90 24 {plot_top + plot_height / 2:.1f})">'
        f"Latency (ms)</text>"
    )

    # Axes
    lines.append(
        f'  <line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" '
        f'y2="{plot_bottom}" stroke="#9CA3AF" stroke-width="1.2"/>'
    )
    lines.append(
        f'  <line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_left + plot_width}" '
        f'y2="{plot_bottom}" stroke="#9CA3AF" stroke-width="1.2"/>'
    )

    # Bars and labels
    for (label, base_val, ulma_val), center_x in zip(groups, group_centers):
        base_x = center_x - bar_gap / 2 - bar_width
        ulma_x = center_x + bar_gap / 2
        base_y = y_pos(base_val)
        ulma_y = y_pos(ulma_val)
        base_h = max(plot_bottom - base_y, 2.0)
        ulma_h = max(plot_bottom - ulma_y, 2.0)

        lines.append(
            f'  <rect x="{base_x:.2f}" y="{plot_bottom - base_h:.2f}" '
            f'width="{bar_width}" height="{base_h:.2f}" fill="{_COLOR_BASELINE}" rx="4"/>'
        )
        lines.append(
            f'  <text x="{base_x + bar_width / 2:.2f}" y="{plot_bottom - base_h - 8:.2f}" '
            f'text-anchor="middle" font-family="{escape(_FONT_FAMILY)}" font-size="11" '
            f'font-weight="600" fill="{_COLOR_TEXT}">{base_val:.1f} ms</text>'
        )

        lines.append(
            f'  <rect x="{ulma_x:.2f}" y="{plot_bottom - ulma_h:.2f}" '
            f'width="{bar_width}" height="{ulma_h:.2f}" fill="{_COLOR_ULMA}" rx="4"/>'
        )
        lines.append(
            f'  <text x="{ulma_x + bar_width / 2:.2f}" y="{plot_bottom - ulma_h - 8:.2f}" '
            f'text-anchor="middle" font-family="{escape(_FONT_FAMILY)}" font-size="11" '
            f'font-weight="600" fill="{_COLOR_TEXT}">{ulma_val:.1f} ms</text>'
        )

        # Group label and speedup pill
        lines.append(
            f'  <text x="{center_x:.2f}" y="{plot_bottom + 24}" text-anchor="middle" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="12" font-weight="600" '
            f'fill="{_COLOR_TEXT}">{escape(label)}</text>'
        )
        badge = _format_speedup(base_val, ulma_val)
        lines.append(
            f'  <text x="{center_x:.2f}" y="{plot_bottom + 42}" text-anchor="middle" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="11" font-weight="600" '
            f'fill="{_COLOR_ULMA}">{escape(badge)}</text>'
        )

    # Legend
    legend_y = height - 26
    lines.extend(
        [
            f'  <rect x="235" y="{legend_y - 11}" width="14" height="14" '
            f'fill="{_COLOR_BASELINE}" rx="3"/>',
            f'  <text x="255" y="{legend_y}" font-family="{escape(_FONT_FAMILY)}" '
            f'font-size="12" fill="{_COLOR_TEXT}">Baseline Text RAG</text>',
            f'  <rect x="410" y="{legend_y - 11}" width="14" height="14" '
            f'fill="{_COLOR_ULMA}" rx="3"/>',
            f'  <text x="430" y="{legend_y}" font-family="{escape(_FONT_FAMILY)}" '
            f'font-size="12" fill="{_COLOR_TEXT}">ULMA-RAG (KV-Cache)</text>',
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def render_ablation_summary_svg(report: dict[str, Any]) -> str:
    """Render Context Compression Ratio and AST vs Text chunk count ablation SVG."""
    comparison = report.get("comparison", {})
    if not isinstance(comparison, dict):
        comparison = {}
    ablations = report.get("ablations", {})
    if not isinstance(ablations, dict):
        ablations = {}
    ast_vs_text = ablations.get("ast_vs_text", {})
    if not isinstance(ast_vs_text, dict):
        ast_vs_text = {}

    ast_nodes = _safe_float(ast_vs_text, "ast_node_count", 0.0)
    text_chunks = _safe_float(ast_vs_text, "text_chunk_count", 0.0)
    ast_chars = _safe_float(ast_vs_text, "ast_total_chars", 0.0)
    text_chars = _safe_float(ast_vs_text, "text_total_chars", 0.0)
    base_vram = _safe_float(comparison, "baseline_peak_vram_gb", 0.0)
    ulma_vram = _safe_float(comparison, "ulma_peak_vram_gb", 0.0)
    unit_reduction = (text_chunks / ast_nodes) if ast_nodes > 0 else 1.0
    show_vram = base_vram > 0.0 and ulma_vram > 0.0

    width = 820
    height = 440
    panel_top = 92
    panel_height = 248
    panel_bottom = panel_top + panel_height
    left_x = 70
    left_w = 310
    right_x = 450
    right_w = 310

    max_chunks = max(ast_nodes, text_chunks, 1.0) * 1.25
    max_right = (max(base_vram, ulma_vram, 0.1) * 1.25) if show_vram else (max(ast_chars, text_chars, 1.0) * 1.25)

    def bar_h(val: float, max_val: float) -> float:
        return max((val / max_val) * (panel_height - 28), 3.0)

    subtitle = (
        f"Index Reduction: {unit_reduction:.2f}x fewer units | Peak VRAM: {ulma_vram:.2f} GB vs {base_vram:.2f} GB (Lower is better)"
        if show_vram
        else f"Index Reduction: {unit_reduction:.2f}x fewer units ({int(round(ast_nodes))} AST Nodes vs {int(round(text_chunks))} Text Chunks)"
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="ULMA-RAG Ablation Summary: AST Index Reduction and Peak VRAM">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{_COLOR_BG}" rx="8"/>',
        f'  <text x="{width / 2:.1f}" y="34" text-anchor="middle" '
        f'font-family="{escape(_FONT_FAMILY)}" font-size="18" font-weight="700" '
        f'fill="{_COLOR_TEXT}">ULMA-RAG Ablation Summary: AST Indexing &amp; Memory Efficiency</text>',
        f'  <text x="{width / 2:.1f}" y="56" text-anchor="middle" '
        f'font-family="{escape(_FONT_FAMILY)}" font-size="12" fill="{_COLOR_MUTED}">'
        f"{escape(subtitle)}</text>",
    ]

    # Left panel: Chunk vs AST Node count
    lines.extend(
        [
            f'  <rect x="{left_x}" y="{panel_top}" width="{left_w}" height="{panel_height}" '
            f'fill="{_COLOR_PANEL}" stroke="{_COLOR_GRID}" rx="6"/>',
            f'  <text x="{left_x + left_w / 2:.1f}" y="{panel_top - 12}" text-anchor="middle" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="13" font-weight="700" '
            f'fill="{_COLOR_TEXT}">Index Unit Count (Text Chunks vs. AST Nodes)</text>',
        ]
    )

    left_bars = [
        ("Text Chunks", text_chunks, _COLOR_BASELINE, left_x + 58),
        ("AST Nodes", ast_nodes, _COLOR_ULMA, left_x + 184),
    ]
    for label, val, color, bx in left_bars:
        bh = bar_h(val, max_chunks)
        by = panel_bottom - bh
        lines.append(
            f'  <rect x="{bx:.1f}" y="{by:.2f}" width="68" height="{bh:.2f}" '
            f'fill="{color}" rx="4"/>'
        )
        lines.append(
            f'  <text x="{bx + 34:.1f}" y="{by - 8:.2f}" text-anchor="middle" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="12" font-weight="600" '
            f'fill="{_COLOR_TEXT}">{int(round(val))}</text>'
        )
        lines.append(
            f'  <text x="{bx + 34:.1f}" y="{panel_bottom + 22}" text-anchor="middle" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="12" font-weight="600" '
            f'fill="{_COLOR_TEXT}">{escape(label)}</text>'
        )

    # Right panel: Peak VRAM (GPU runs) or Indexed Payload Size (synthetic CPU runs)
    right_title = "Peak VRAM Footprint (GB, Lower is Better)" if show_vram else "Indexed Payload Size (Chars)"
    lines.extend(
        [
            f'  <rect x="{right_x}" y="{panel_top}" width="{right_w}" height="{panel_height}" '
            f'fill="{_COLOR_PANEL}" stroke="{_COLOR_GRID}" rx="6"/>',
            f'  <text x="{right_x + right_w / 2:.1f}" y="{panel_top - 12}" text-anchor="middle" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="13" font-weight="700" '
            f'fill="{_COLOR_TEXT}">{escape(right_title)}</text>',
        ]
    )

    if show_vram:
        right_bars = [
            ("Baseline RAG", base_vram, _COLOR_BASELINE, right_x + 58, f"{base_vram:.2f} GB"),
            ("ULMA-RAG", ulma_vram, _COLOR_ULMA, right_x + 184, f"{ulma_vram:.2f} GB"),
        ]
    else:
        right_bars = [
            ("Text Payload", text_chars, _COLOR_BASELINE, right_x + 58, f"{int(round(text_chars)):,} ch"),
            ("AST Payload", ast_chars, _COLOR_ULMA, right_x + 184, f"{int(round(ast_chars)):,} ch"),
        ]

    for label, val, color, bx, val_text in right_bars:
        bh = bar_h(val, max_right)
        by = panel_bottom - bh
        lines.append(
            f'  <rect x="{bx:.1f}" y="{by:.2f}" width="68" height="{bh:.2f}" '
            f'fill="{color}" rx="4"/>'
        )
        lines.append(
            f'  <text x="{bx + 34:.1f}" y="{by - 8:.2f}" text-anchor="middle" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="11" font-weight="600" '
            f'fill="{_COLOR_TEXT}">{escape(val_text)}</text>'
        )
        lines.append(
            f'  <text x="{bx + 34:.1f}" y="{panel_bottom + 22}" text-anchor="middle" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="12" font-weight="600" '
            f'fill="{_COLOR_TEXT}">{escape(label)}</text>'
        )

    # Footer summary callout badge (wide enough to prevent text overflow)
    badge_w = 560
    badge_x = (width - badge_w) / 2
    badge_y = height - 48
    vram_pct = ((base_vram - ulma_vram) / base_vram * 100.0) if (show_vram and base_vram > 0) else 0.0
    badge_tail = (
        f" · Peak VRAM: -{vram_pct:.1f}% ({ulma_vram:.2f} GB vs {base_vram:.2f} GB)"
        if show_vram
        else f" ({int(round(ast_nodes))} AST Nodes vs {int(round(text_chunks))} Text Chunks)"
    )
    lines.extend(
        [
            f'  <rect x="{badge_x:.1f}" y="{badge_y}" width="{badge_w}" height="32" '
            f'fill="#ECFDF5" stroke="{_COLOR_ULMA}" stroke-width="1.2" rx="16"/>',
            f'  <text x="{width / 2:.1f}" y="{badge_y + 21}" text-anchor="middle" '
            f'font-family="{escape(_FONT_FAMILY)}" font-size="12" font-weight="700" '
            f'fill="{_COLOR_TEXT}">AST Index Reduction: '
            f'<tspan fill="{_COLOR_ULMA}">{unit_reduction:.2f}x fewer units</tspan>'
            f"{escape(badge_tail)}</text>",
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def load_benchmark_report(input_path: str | Path | None) -> dict[str, Any]:
    """Load benchmark JSON from ``input_path``, or run ``run_synthetic_benchmark()`` if omitted."""
    if input_path is None:
        from benchmarks.run_eval import run_synthetic_benchmark

        try:
            report = run_synthetic_benchmark()
        except Exception as exc:
            raise RuntimeError(f"Synthetic benchmark execution failed: {exc}") from exc
        if not isinstance(report, dict):
            raise ValueError("run_synthetic_benchmark() did not return a dictionary.")
        return report
    else:
        path = Path(input_path)
        try:
            raw_text = path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Failed to load benchmark JSON '{path}': {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Benchmark JSON '{path}' must be a top-level object.")
        return parsed


def generate_figures(report: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """Write ``ttft_e2e_comparison.svg`` and ``ablation_summary.svg`` to ``out_dir``."""
    target_dir = Path(out_dir)
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Failed to create output directory '{target_dir}': {exc}") from exc

    ttft_path = target_dir / "ttft_e2e_comparison.svg"
    ablation_path = target_dir / "ablation_summary.svg"

    ttft_svg = render_ttft_e2e_svg(report)
    ablation_svg = render_ablation_summary_svg(report)

    try:
        ttft_path.write_text(ttft_svg, encoding="utf-8")
        ablation_path.write_text(ablation_svg, encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Failed to write SVG figure files to '{target_dir}': {exc}") from exc

    return {
        "ttft_e2e_comparison": ttft_path,
        "ablation_summary": ablation_path,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating SVG paper figures."""
    parser = argparse.ArgumentParser(
        description="Generate vector-sharp SVG paper figures from ULMA-RAG benchmark JSON."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to benchmark JSON report. If omitted, runs run_synthetic_benchmark().",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "paper" / "figures",
        help="Output directory for generated SVG figures (default: paper/figures).",
    )
    args = parser.parse_args(argv)

    try:
        report = load_benchmark_report(args.input)
        outputs = generate_figures(report, args.out_dir)
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for name, path in outputs.items():
        print(f"Generated {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
