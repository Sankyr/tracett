#!/usr/bin/env python3
"""Generate publication-quality SVG figures directly from `checkpoints/exp05..exp21c*.json`.

Zero external dependencies (pure Python stdlib SVG generation) so figures are 100%
reproducible across any Python environment and render crisply at any zoom level.

Usage:
    .venv/bin/python experiments/make_figures.py
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
FIG_DIR = ROOT / "docs" / "figures"

# Cohesive colorblind-safe publication palette (Okabe-Ito inspired)
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#EA580C"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#475569"
C_LIGHT_GRID = "#E2E8F0"
C_AXIS = "#334155"
C_BG = "#FFFFFF"
C_TEXT = "#0F172A"
C_MUTED = "#64748B"


def _load(name: str) -> dict[str, Any]:
    p = CKPT_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _esc(s: str) -> str:
    return html.escape(str(s))


class SVGCanvas:
    """Minimal helper for clean, publication-grade vector SVG plots."""

    def __init__(self, width: int, height: int, title: str = "", subtitle: str = "") -> None:
        self.w = width
        self.h = height
        self.elems: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
            "<style>",
            'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }',
            ".title { font-size: 17px; font-weight: 700; fill: #0F172A; }",
            ".subtitle { font-size: 12px; fill: #475569; }",
            ".panel-title { font-size: 13.5px; font-weight: 700; fill: #0F172A; }",
            ".axis-label { font-size: 11.5px; font-weight: 600; fill: #334155; }",
            ".tick { font-size: 10.5px; fill: #475569; }",
            ".val { font-size: 10px; font-weight: 600; fill: #0F172A; }",
            ".legend { font-size: 11px; fill: #1E293B; }",
            ".note { font-size: 10px; fill: #64748B; }",
            "</style>",
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="{C_BG}" rx="6"/>',
        ]
        if title:
            self.elems.append(f'<text x="24" y="28" class="title">{_esc(title)}</text>')
        if subtitle:
            self.elems.append(f'<text x="24" y="46" class="subtitle">{_esc(subtitle)}</text>')

    def add(self, raw: str) -> None:
        self.elems.append(raw)

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = C_AXIS,
        sw: float = 1.5,
        dash: str = "",
        opacity: float = 1.0,
    ) -> None:
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        o_attr = f' stroke-opacity="{opacity}"' if opacity < 1.0 else ""
        self.elems.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d_attr}{o_attr}/>'
        )

    def polyline(
        self,
        pts: list[tuple[float, float]],
        *,
        stroke: str,
        sw: float = 2.4,
        dash: str = "",
    ) -> None:
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.elems.append(
            f'<polyline fill="none" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linejoin="round" stroke-linecap="round"{d_attr} points="{pstr}"/>'
        )

    def circle(self, cx: float, cy: float, r: float, *, fill: str, stroke: str = "#FFFFFF", sw: float = 1.5) -> None:
        self.elems.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str,
        stroke: str = "none",
        sw: float = 0.0,
        rx: float = 2.0,
        opacity: float = 1.0,
    ) -> None:
        o_attr = f' fill-opacity="{opacity}"' if opacity < 1.0 else ""
        self.elems.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0.0, w):.1f}" height="{max(0.0, h):.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}"{o_attr}/>'
        )

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        cls: str = "tick",
        anchor: str = "start",
        fill: str | None = None,
        rotate: float | None = None,
    ) -> None:
        f_attr = f' fill="{fill}"' if fill else ""
        r_attr = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate is not None else ""
        self.elems.append(
            f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}"{f_attr}{r_attr}>{_esc(s)}</text>'
        )

    def legend_row(self, x: float, y: float, items: list[tuple[str, str, str]]) -> None:
        """Render horizontal legend: items = [(label, color, style='line'|'dashed'|'box')]."""
        cx = x
        for label, color, style in items:
            if style == "box":
                self.rect(cx, y - 9, 12, 10, fill=color, rx=2)
            elif style == "dashed":
                self.line(cx, y - 4, cx + 16, y - 4, stroke=color, sw=2.4, dash="4,3")
            else:
                self.line(cx, y - 4, cx + 16, y - 4, stroke=color, sw=2.6)
                self.circle(cx + 8, y - 4, 3.2, fill=color)
            self.text(cx + 21, y, label, cls="legend")
            cx += 28 + len(label) * 6.4

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.elems + ["</svg>"]) + "\n", encoding="utf-8")


def _draw_axes(
    svg: SVGCanvas,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    *,
    y_min: float,
    y_max: float,
    y_ticks: list[float],
    y_fmt: Any,
    x_labels: list[str],
    title: str,
    y_label: str = "",
    x_label: str = "",
) -> tuple[Any, Any]:
    svg.rect(x0, y0, pw, ph, fill="#F8FAFC", stroke="#CBD5E1", sw=1.0, rx=3)
    svg.text(x0, y0 - 10, title, cls="panel-title")

    def y_map(v: float) -> float:
        frac = (v - y_min) / max(1e-9, y_max - y_min)
        return y0 + ph - frac * ph

    for yt in y_ticks:
        yy = y_map(yt)
        svg.line(x0, yy, x0 + pw, yy, stroke=C_LIGHT_GRID, sw=1.0)
        svg.text(x0 - 7, yy + 3.5, y_fmt(yt), cls="tick", anchor="end")

    svg.line(x0, y0 + ph, x0 + pw, y0 + ph, stroke=C_AXIS, sw=1.2)
    svg.line(x0, y0, x0, y0 + ph, stroke=C_AXIS, sw=1.2)

    n = len(x_labels)
    def x_map(i: float) -> float:
        if n <= 1:
            return x0 + pw / 2.0
        return x0 + (i + 0.5) * (pw / n)

    for i, xl in enumerate(x_labels):
        xx = x_map(i)
        svg.line(xx, y0 + ph, xx, y0 + ph + 4, stroke=C_AXIS, sw=1.0)
        svg.text(xx, y0 + ph + 16, xl, cls="tick", anchor="middle")

    if y_label:
        svg.text(x0 - 40, y0 + ph / 2.0, y_label, cls="axis-label", anchor="middle", rotate=-90)
    if x_label:
        svg.text(x0 + pw / 2.0, y0 + ph + 34, x_label, cls="axis-label", anchor="middle")

    return x_map, y_map


# =============================================================================
# Figure 1: 3-Zone vs. Flat CoT Multi-Failure Depth Scaling (Exp 06 + Exp 07)
# =============================================================================

def make_fig1_depth_scaling() -> None:
    e06 = _load("exp06_matched_depth_ablation.json")
    models = e06["models"]
    depths = ["0", "1", "2", "3", "4"]
    x_labels = [f"k={d}" for d in depths]

    svg = SVGCanvas(
        1040,
        420,
        title="Figure 1: Matched-Training 3-Zone vs. Flat CoT Multi-Failure Depth Scaling (Exp 06)",
        subtitle="Matched 12l_256d SFT checkpoints (identical 20K problems & 1.89M target tokens), greedy k=1 across k_fail = 0..4 (n = 100).",
    )
    svg.legend_row(
        24,
        70,
        [
            ("3-Zone + WIT (native)", C_BLUE, "line"),
            ("3-Zone no-WIT (native)", C_TEAL, "line"),
            ("Flat CoT (native, no truncation)", C_ORANGE, "dashed"),
        ],
    )

    series = [
        ("three_zone_wit", C_BLUE, ""),
        ("three_zone_no_wit", C_TEAL, ""),
        ("flat_cot", C_ORANGE, "5,3"),
    ]

    # Panel A: Greedy pass@1 (%)
    xm, ym = _draw_axes(
        svg, 65, 102, 275, 250,
        y_min=75, y_max=102, y_ticks=[80, 85, 90, 95, 100], y_fmt=lambda v: f"{v:.0f}%",
        x_labels=x_labels, title="A. Recovery Pass@1 (%)", y_label="Greedy Pass@1", x_label="Forced Failure Depth",
    )
    for key, col, dash in series:
        pts = [(xm(i), ym(models[key]["greedy_k1"][d]["pass@1"] * 100.0)) for i, d in enumerate(depths)]
        svg.polyline(pts, stroke=col, dash=dash)
        for i, (px, py) in enumerate(pts):
            svg.circle(px, py, 3.8, fill=col)
            if i == 4:
                val = models[key]["greedy_k1"]["4"]["pass@1"] * 100.0
                dy = -10 if key == "three_zone_no_wit" else (14 if key == "flat_cot" else 3)
                svg.text(px + 6, py + dy, f"{val:.0f}%", cls="val", fill=col)

    # Panel B: Average Peak Prompt Tokens
    xm, ym = _draw_axes(
        svg, 405, 102, 275, 250,
        y_min=0, y_max=1200, y_ticks=[0, 300, 600, 900, 1200], y_fmt=lambda v: f"{v:.0f}",
        x_labels=x_labels, title="B. Average Peak Prompt Tokens", y_label="Tokens", x_label="Forced Failure Depth",
    )
    for key, col, dash in series:
        pts = [(xm(i), ym(models[key]["greedy_k1"][d]["avg_peak_prompt_tokens"])) for i, d in enumerate(depths)]
        svg.polyline(pts, stroke=col, dash=dash)
        for i, (px, py) in enumerate(pts):
            svg.circle(px, py, 3.8, fill=col)
            if i == 4:
                val = models[key]["greedy_k1"]["4"]["avg_peak_prompt_tokens"]
                dy = -8 if key == "flat_cot" else (12 if key == "three_zone_no_wit" else -8)
                svg.text(px - 6, py + dy, f"{val:.0f}", cls="val", anchor="end", fill=col)

    # Panel C: Peak Eval VRAM (GB) & Throughput
    xm, ym = _draw_axes(
        svg, 745, 102, 270, 250,
        y_min=0.0, y_max=2.6, y_ticks=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5], y_fmt=lambda v: f"{v:.1f}GB",
        x_labels=x_labels, title="C. Peak Eval VRAM (Greedy k=1)", y_label="VRAM (GB)", x_label="Forced Failure Depth",
    )
    for key, col, dash in series:
        pts = [(xm(i), ym(models[key]["greedy_k1"][d]["peak_vram_gb"])) for i, d in enumerate(depths)]
        svg.polyline(pts, stroke=col, dash=dash)
        for i, (px, py) in enumerate(pts):
            svg.circle(px, py, 3.8, fill=col)
            if i == 4:
                val = models[key]["greedy_k1"]["4"]["peak_vram_gb"]
                ep_s = models[key]["greedy_k1"]["4"]["episodes_per_sec"]
                dy = -8 if key == "flat_cot" else (13 if key == "three_zone_no_wit" else -8)
                svg.text(px - 4, py + dy, f"{val:.2f}GB ({ep_s:.1f} ep/s)", cls="val", anchor="end", fill=col)

    svg.text(
        24, 404,
        "At k_fail = 4, 3-Zone no-WIT outperforms matched Flat CoT by +12.0 pp (95% vs. 83%), uses 2.47x fewer tokens (441 vs. 1,088), 2.31x less VRAM, and runs 2.9x faster.",
        cls="note",
    )
    svg.save(FIG_DIR / "fig1_depth_scaling_3zone_vs_flat.svg")


# =============================================================================
# Figure 2: Recency-Bounded WIT Pareto Frontier (Exp 07 + Exp 09)
# =============================================================================

def make_fig2_wit_pareto() -> None:
    e07 = _load("exp07_fullset_eval.json")
    e09 = _load("exp09_track_b_sft.json")

    svg = SVGCanvas(
        1040,
        420,
        title="Figure 2: Recency-Bounded WIT Policy Pareto Frontier Across Track A (Exp 07) & Track B (Exp 09)",
        subtitle="WIT lifts synthesis accuracy on Track A (ID 500, R1 140), while WitPolicy::Latest(1) preserves Track-B recovery with bounded context.",
    )

    # Panel A: Track-A Full-Set GRPO WIT vs no_wit (Exp 07)
    ta_cats = ["ID 500", "Rung-1 140", "k4 ModCut", "k6 DAG"]
    wit_vals = [
        e07["id_frozen_500"]["grpo_v3_ood_curriculum"]["pass@1"] * 100.0,
        e07["rung1_140"]["grpo_v3_ood_curriculum"]["pass@1"] * 100.0,
        e07["deep_id_200"]["grpo_v3_ood_curriculum"]["k_fail_4"]["per_family"]["modular_cut"]["pass@1"] * 100.0,
        e07["deep_id_200"]["grpo_v3_ood_curriculum"]["k_fail_6"]["per_family"]["multi_arg_dag"]["pass@1"] * 100.0,
    ]
    nowit_vals = [
        e07["id_frozen_500"]["grpo_v3_no_wit"]["pass@1"] * 100.0,
        e07["rung1_140"]["grpo_v3_no_wit"]["pass@1"] * 100.0,
        e07["deep_id_200"]["grpo_v3_no_wit"]["k_fail_4"]["per_family"]["modular_cut"]["pass@1"] * 100.0,
        e07["deep_id_200"]["grpo_v3_no_wit"]["k_fail_6"]["per_family"]["multi_arg_dag"]["pass@1"] * 100.0,
    ]
    p_notes = ["p=0.012", "p=3e-5", "p=0.004", "p=0.041"]

    svg.legend_row(
        24, 70,
        [
            ("Track A: WIT (all)", C_BLUE, "box"),
            ("Track A: no-WIT", C_TEAL, "box"),
            ("Track B: all", C_BLUE, "line"),
            ("Track B: latest_1 (Pareto)", C_PURPLE, "line"),
            ("Track B: none", C_RED, "dashed"),
        ],
    )

    xm, ym = _draw_axes(
        svg, 65, 102, 415, 250,
        y_min=30, y_max=105, y_ticks=[40, 60, 80, 100], y_fmt=lambda v: f"{v:.0f}%",
        x_labels=ta_cats, title="A. Track-A Split: WIT vs. no-WIT (Exp 07 Full-Set GRPO)", y_label="Greedy Pass@1 (%)",
    )
    bw = 32.0
    for i in range(len(ta_cats)):
        cx = xm(i)
        y1 = ym(wit_vals[i])
        y2 = ym(nowit_vals[i])
        svg.rect(cx - bw - 2, y1, bw, ym(30) - y1, fill=C_BLUE)
        svg.rect(cx + 2, y2, bw, ym(30) - y2, fill=C_TEAL)
        svg.text(cx - bw / 2 - 2, y1 - 5, f"{wit_vals[i]:.1f}%", cls="val", anchor="middle", fill=C_BLUE)
        svg.text(cx + bw / 2 + 2, y2 - 5, f"{nowit_vals[i]:.1f}%", cls="val", anchor="middle", fill=C_TEAL)
        svg.text(cx, ym(30) - 8, p_notes[i], cls="note", anchor="middle")

    # Panel B: Track-B reach_invariants k=0..4 (all vs latest_1 vs none)
    rwd = e09["reach_wit_depth"]
    ks = ["k0", "k1", "k2", "k3", "k4"]
    xm2, ym2 = _draw_axes(
        svg, 555, 102, 460, 250,
        y_min=20, y_max=105, y_ticks=[20, 40, 60, 80, 100], y_fmt=lambda v: f"{v:.0f}%",
        x_labels=["k=0", "k=1", "k=2", "k=3", "k=4"],
        title="B. Track-B Reachability (n=100): all vs. latest_1 vs. none (Exp 09)",
        y_label="Greedy Pass@1 (%)", x_label="Forced Failure Depth (E_TEST WIT cycles)",
    )
    for pol, col, dash in [("all", C_BLUE, ""), ("latest_1", C_PURPLE, ""), ("none", C_RED, "5,3")]:
        pts = [(xm2(i), ym2(rwd[k][pol]["pass@1"] * 100.0)) for i, k in enumerate(ks)]
        svg.polyline(pts, stroke=col, dash=dash)
        for i, (px, py) in enumerate(pts):
            svg.circle(px, py, 4.0, fill=col)
            if i == 4:
                tok = rwd[ks[i]][pol]["avg_peak_prompt_tokens"]
                val = rwd[ks[i]][pol]["pass@1"] * 100.0
                dy = -10 if pol == "all" else (14 if pol == "latest_1" else -8)
                svg.text(px - 6, py + dy, f"{pol}: {val:.0f}% ({tok:.0f} tok)", cls="val", anchor="end", fill=col)

    svg.text(
        24, 404,
        "WitPolicy::Latest(1) achieves the exact 89% k_fail=4 accuracy of 'all' (p=1.00) with -13.1% shorter prompts (417 vs. 480 tok) while avoiding 'none' collapse (57%).",
        cls="note",
    )
    svg.save(FIG_DIR / "fig2_wit_pareto_frontier.svg")


# =============================================================================
# Figure 3: 2x2 MUDD x XSA Factorial Interaction (Exp 08)
# =============================================================================

def make_fig3_mudd_xsa() -> None:
    e08 = _load("exp08_mudd_xsa_ablation.json")
    variants = [
        ("sft_v2_plain", "Plain (9.71M)", C_TEAL),
        ("sft_v2_xsa_only", "XSA-only (9.71M)", C_BLUE),
        ("sft_v2_mudd_only", "MUDD-only (10.0M)", C_ORANGE),
        ("sft_v2", "MUDD+XSA (10.0M)", C_PURPLE),
    ]

    svg = SVGCanvas(
        1040,
        420,
        title="Figure 3: 2x2 MUDD x XSA Factorial Architecture Ablation on data/sft_v2/ (Exp 08)",
        subtitle="Plain beats MUDD+XSA on Rung-1 OOD (+6.5 pp, p=0.023), runs 1.62x faster, and uses 2.7x less train VRAM; MUDD x XSA helps only at extreme k_fail=6.",
    )
    svg.legend_row(24, 70, [(lbl, col, "box") for _, lbl, col in variants])

    # Panel A: Grouped Accuracy Bars across R1 140, OOD 180, Deep k4 200, Deep k6 200, k6 DAG 50
    cats = ["Rung-1 (140)", "OOD (180)", "k_fail=4 (200)", "k_fail=6 (200)", "k6 DAG (50)"]
    xm, ym = _draw_axes(
        svg, 65, 102, 620, 250,
        y_min=0, y_max=105, y_ticks=[0, 20, 40, 60, 80, 100], y_fmt=lambda v: f"{v:.0f}%",
        x_labels=cats, title="A. Generalization vs. Extreme-Depth Recovery (%)", y_label="Greedy Pass@1 (%)",
    )
    bw = 22.0
    offsets = [-1.5 * bw - 3, -0.5 * bw - 1, 0.5 * bw + 1, 1.5 * bw + 3]
    for vi, (vk, _, col) in enumerate(variants):
        vals = [
            e08["rung1_140"][vk]["pass@1"] * 100.0,
            e08["ood_frozen_180"][vk]["pass@1"] * 100.0,
            e08["deep_id_200"][vk]["k_fail_4"]["pass@1"] * 100.0,
            e08["deep_id_200"][vk]["k_fail_6"]["pass@1"] * 100.0,
            e08["deep_id_200"][vk]["k_fail_6"]["per_family"]["multi_arg_dag"]["pass@1"] * 100.0,
        ]
        for ci, v in enumerate(vals):
            bx = xm(ci) + offsets[vi] - bw / 2.0
            by = ym(v)
            svg.rect(bx, by, bw, ym(0) - by, fill=col)
            svg.text(bx + bw / 2.0, by - 4, f"{v:.0f}", cls="val", anchor="middle", fill=col)

    # Panel B: Systems Efficiency (Peak Train VRAM & k4 Rollout Throughput)
    xm2, ym2 = _draw_axes(
        svg, 745, 102, 270, 250,
        y_min=0, y_max=7.0, y_ticks=[0, 2, 4, 6], y_fmt=lambda v: f"{v:.0f}",
        x_labels=["Plain", "XSA", "MUDD", "M+X"],
        title="B. Train VRAM (GB) & Speed (ep/s)", y_label="GB / ep/s",
    )
    # Train VRAM from Exp 08 report/JSON + live k4 ep/s from JSON
    train_vrams = {"sft_v2_plain": 2.33, "sft_v2_xsa_only": 2.41, "sft_v2_mudd_only": 6.26, "sft_v2": 6.28}
    for vi, (vk, _, col) in enumerate(variants):
        cx = xm2(vi)
        vram = train_vrams[vk]
        eps = e08["deep_id_200"][vk]["k_fail_4"]["episodes_per_sec"]
        yv = ym2(vram)
        ye = ym2(eps)
        svg.rect(cx - 20, yv, 18, ym2(0) - yv, fill=col, opacity=0.85)
        svg.rect(cx + 2, ye, 18, ym2(0) - ye, fill=C_SLATE, opacity=0.65)
        svg.text(cx - 11, yv - 4, f"{vram:.1f}G", cls="note", anchor="middle", fill=col)
        svg.text(cx + 11, ye - 4, f"{eps:.1f}", cls="note", anchor="middle", fill=C_SLATE)

    svg.text(
        24, 404,
        "Left bar in Panel B = Peak Train VRAM (GB); Right gray bar = k_fail=4 KV-cached rollout throughput (ep/s). MUDD-only overfits ID (99.0%) and collapses OOD (40.7% R1).",
        cls="note",
    )
    svg.save(FIG_DIR / "fig3_mudd_xsa_factorial.svg")


# =============================================================================
# Figure 4: Joint A+B Transfer, Step-Matched Control, & Unmasked Parity
# =============================================================================

def make_fig4_joint_transfer_and_controls() -> None:
    e10 = _load("exp10_track_b_grpo.json")
    e11 = _load("exp11_joint_ab.json")
    e13b = _load("exp13b_reviewer_controls.json")
    e14p = _load("exp14_powered_transfer.json")
    e14 = _load("exp14_phase63_results.json")

    svg = SVGCanvas(
        1040,
        420,
        title="Figure 4: Joint A+B Cross-Domain Transfer, Step-Matched Control, & Unmasked Decoding (Exp 11/13b/14)",
        subtitle="Separating optimization horizon (+7/30) from Joint A+B transfer (+4/30 on Lean 30; +10/105 p=0.021 on Lean 105) and verifying raw 256-way unmasked mastery.",
    )

    # Panel A: Step-Matched Decomposition on Lean Init 30 & Lean Extended 105
    cats_a = ["TB SFT\n(1,600 st)", "TB SFT\n(3,920 st)", "Joint v1\n(3,920 st)", "Joint v2\n(4,608 st)"]
    l30 = [
        14 / 30 * 100.0,  # Exp 10/11 TB specialist 1600 steps (14/30)
        e13b["control2_stepmatched"]["benchmarks"]["lean_init_30_k1"]["pass_count"] / 30 * 100.0,
        e11["track_b"]["lean_init_30_k1"]["pass_count"] / 30 * 100.0,
        e14["models"]["sft_joint_ab_v2"]["benchmarks"]["lean_init_30_k1"]["pass_count"] / 30 * 100.0,
    ]
    l105 = [
        None,
        e14p["sft_track_b_stepmatched"]["lean_105_k1"]["pass_count"] / 105 * 100.0,
        e14p["sft_joint_ab_v1"]["lean_105_k1"]["pass_count"] / 105 * 100.0,
        e14["models"]["sft_joint_ab_v2"]["lean_105_k1"]["pass_count"] / 105 * 100.0,
    ]

    svg.legend_row(
        24, 70,
        [
            ("Lean Init 30 (greedy k=1)", C_BLUE, "box"),
            ("Lean Extended 105 (greedy k=1, 0 pure ax)", C_PURPLE, "box"),
            ("Masked (LL(2) mask.rs)", C_TEAL, "box"),
            ("Raw Unmasked (256-way, use_mask=False)", C_ORANGE, "box"),
        ],
    )

    xm, ym = _draw_axes(
        svg, 65, 102, 435, 250,
        y_min=0, y_max=100, y_ticks=[0, 20, 40, 60, 80, 100], y_fmt=lambda v: f"{v:.0f}%",
        x_labels=["TB 1.6K", "TB 3.9K", "Joint v1 3.9K", "Joint v2 4.6K"],
        title="A. Optimization Horizon vs. Joint Transfer (Lean 30 & 105)", y_label="Greedy Pass@1 (%)",
    )
    bw = 30.0
    for i in range(4):
        cx = xm(i)
        y1 = ym(l30[i])
        svg.rect(cx - bw - 2 if l105[i] is not None else cx - bw / 2, y1, bw, ym(0) - y1, fill=C_BLUE)
        tx1 = cx - bw / 2 - 2 if l105[i] is not None else cx
        svg.text(tx1, y1 - 5, f"{l30[i]:.0f}%", cls="val", anchor="middle", fill=C_BLUE)
        if l105[i] is not None:
            y2 = ym(l105[i])
            svg.rect(cx + 2, y2, bw, ym(0) - y2, fill=C_PURPLE)
            svg.text(cx + bw / 2 + 2, y2 - 5, f"{l105[i]:.1f}%", cls="val", anchor="middle", fill=C_PURPLE)
    svg.text(xm(2.5), ym(66), "Joint v2 vs TB 3.9K: p=0.0213", cls="note", anchor="middle", fill=C_PURPLE)

    # Panel B: Control 1 Masked vs Raw Unmasked (Exp 13b + Exp 14 Souper)
    c1p = e13b["control1_unmasked"]["paired_unmasked_vs_masked"]
    cats_b = ["Spec 9", "TA ID 500", "TA R1 140", "TB ID 500", "Lean 30", "Souper 52"]
    masked_b = [
        (c1p["spec_track_a_4"]["overall"]["b_pass"] + c1p["spec_track_b_5"]["overall"]["b_pass"]) / 9 * 100,
        c1p["track_a_id_500"]["overall"]["b_pass"] / 500 * 100,
        c1p["track_a_rung1_140"]["overall"]["b_pass"] / 140 * 100,
        c1p["track_b_id_500"]["overall"]["b_pass"] / 500 * 100,
        c1p["lean_init_30"]["overall"]["b_pass"] / 30 * 100,
        e14["models"]["grpo_joint_ab_v2"]["souper_52_k1"]["pass_count"] / 52 * 100,
    ]
    unmasked_b = [
        (c1p["spec_track_a_4"]["overall"]["a_pass"] + c1p["spec_track_b_5"]["overall"]["a_pass"]) / 9 * 100,
        c1p["track_a_id_500"]["overall"]["a_pass"] / 500 * 100,
        c1p["track_a_rung1_140"]["overall"]["a_pass"] / 140 * 100,
        c1p["track_b_id_500"]["overall"]["a_pass"] / 500 * 100,
        c1p["lean_init_30"]["overall"]["a_pass"] / 30 * 100,
        e14["models"]["grpo_joint_ab_v2"]["souper_52_unmasked_k1"]["pass_count"] / 52 * 100,
    ]

    xm2, ym2 = _draw_axes(
        svg, 560, 102, 455, 250,
        y_min=0, y_max=108, y_ticks=[0, 25, 50, 75, 100], y_fmt=lambda v: f"{v:.0f}%",
        x_labels=cats_b, title="B. Masked vs. Raw 256-Way Unmasked Decoding (Exp 13b / 14)", y_label="Greedy Pass@1 (%)",
    )
    bw2 = 22.0
    for i in range(len(cats_b)):
        cx = xm2(i)
        y1, y2 = ym2(masked_b[i]), ym2(unmasked_b[i])
        svg.rect(cx - bw2 - 1, y1, bw2, ym2(0) - y1, fill=C_TEAL)
        svg.rect(cx + 1, y2, bw2, ym2(0) - y2, fill=C_ORANGE)
        svg.text(cx, min(y1, y2) - 5, f"{unmasked_b[i]:.0f}%", cls="note", anchor="middle")

    svg.text(
        24, 404,
        "Raw unmasked decoding matches masked decoding with 0/1,149 discordant pairs across Spec 9 + TA ID 500 + TA R1 140 + TB ID 500 (and 10/52 identical on Souper 52).",
        cls="note",
    )
    svg.save(FIG_DIR / "fig4_joint_transfer_and_controls.svg")


# =============================================================================
# Figure 5: Test-Time Compute Scaling (9.71M v1/v2 vs 28M v2, Arms A/B/C)
# =============================================================================

def make_fig5_test_time_search() -> None:
    e13 = _load("exp13_test_time_search.json")
    e14b = _load("exp14b_v2_search_and_k4.json")
    e15 = _load("exp15_scaling_and_search.json")
    s28 = e15.get("search_28m", {})

    svg = SVGCanvas(
        1040,
        430,
        title="Figure 5: Compute-Matched Test-Time Search Scaling (B in {16, 64, 256}, 9.71M vs. 28M)",
        subtitle="Cross-Attempt BAN Escalation (Arm B) beats Best-of-N (p=0.039) & BFS-Tree (p=0.022) on Track-A OOD 180 and leads Lean 105 at <= 1.0 GB VRAM.",
    )
    svg.legend_row(
        24, 70,
        [
            ("9.71M v2: Arm A (Best-of-N)", C_BLUE, "line"),
            ("9.71M v2: Arm B (BAN Escal.)", C_PURPLE, "line"),
            ("9.71M v2: Arm C (BFS-Tree)", C_SLATE, "dashed"),
            ("28M v2: Arm B (BAN Escal.)", C_ORANGE, "line"),
            ("9.71M v1: Arm B (Exp 13)", C_RED, "dashed"),
        ],
    )

    budgets = ["16", "64", "256"]
    x_labels = ["B=16", "B=64", "B=256"]

    panels = [
        ("track_a_ood_180", "A. Track-A Frozen OOD (n=180)", 10, 62, [10, 20, 30, 40, 50, 60]),
        ("lean_extended_105", "B. Lean 4 Extended (n=105, 0 pure ax)", 25, 62, [30, 40, 50, 60]),
        ("souper_52", "C. LLVM / Souper BV (n=52)", 10, 32, [10, 15, 20, 25, 30]),
    ]

    xs_panel = [65, 405, 745]
    for p_idx, (bkey, ptitle, ymin, ymax, yticks) in enumerate(panels):
        xm, ym = _draw_axes(
            svg, xs_panel[p_idx], 102, 270, 255,
            y_min=ymin, y_max=ymax, y_ticks=yticks, y_fmt=lambda v: f"{v:.0f}%",
            x_labels=x_labels, title=ptitle, y_label="Pass Rate (%)" if p_idx == 0 else "",
            x_label="Kernel-Step Budget B",
        )
        m10 = e14b["search_benchmarks"][bkey]
        for arm_key, col, dash in [
            ("arm_a_best_of_n", C_BLUE, ""),
            ("arm_b_ban_escalation", C_PURPLE, ""),
            ("arm_c_bfs_tree", C_SLATE, "4,3"),
        ]:
            pts = [(xm(i), ym(m10[arm_key]["at_budget"][B]["pass_rate"] * 100.0)) for i, B in enumerate(budgets)]
            svg.polyline(pts, stroke=col, dash=dash)
            for i, (px, py) in enumerate(pts):
                svg.circle(px, py, 3.8, fill=col)
                if i == 2:
                    v = m10[arm_key]["at_budget"]["256"]["pass_rate"] * 100.0
                    dy = -8 if arm_key == "arm_b_ban_escalation" else (12 if arm_key == "arm_c_bfs_tree" else 3)
                    svg.text(px + 5, py + dy, f"{v:.1f}%", cls="val", fill=col)

        # Overlay 9.71M v1 Exp 13 on Track-A OOD 180
        if bkey == "track_a_ood_180" and bkey in e13.get("benchmarks", {}):
            v1b = e13["benchmarks"][bkey]["arm_b_ban_escalation"]
            pts = [(xm(i), ym(v1b["at_budget"][B]["pass_rate"] * 100.0)) for i, B in enumerate(budgets)]
            svg.polyline(pts, stroke=C_RED, dash="4,3")
            for i, (px, py) in enumerate(pts):
                svg.circle(px, py, 3.2, fill=C_RED)
            svg.text(pts[-1][0] - 4, pts[-1][1] - 7, f"v1: {v1b['at_budget']['256']['pass_rate']*100:.1f}%", cls="note", anchor="end", fill=C_RED)

        # Overlay 28M Arm B (and Arm A if needed) when available in exp15
        if bkey in s28 and "arm_b_ban_escalation" in s28[bkey]:
            b28 = s28[bkey]["arm_b_ban_escalation"]
            pts = [(xm(i), ym(b28["at_budget"][B]["pass_rate"] * 100.0)) for i, B in enumerate(budgets)]
            svg.polyline(pts, stroke=C_ORANGE, sw=2.4)
            for i, (px, py) in enumerate(pts):
                svg.circle(px, py, 3.8, fill=C_ORANGE)
            v28 = b28["at_budget"]["256"]["pass_rate"] * 100.0
            svg.text(pts[-1][0] - 6, pts[-1][1] - 8, f"28M-B: {v28:.1f}%", cls="val", anchor="end", fill=C_ORANGE)

    svg.text(
        24, 412,
        "All arms use identical wit_policy='latest_1' and exact matched kernel-step budgets B <= 256. Pure Lean Init.* proofs carry strictly 0 tracked axioms across all arms.",
        cls="note",
    )
    svg.save(FIG_DIR / "fig5_test_time_search_scaling.svg")


# =============================================================================
# Figure 6: Parameter Scaling Law (3M -> 9.71M -> 28M on data/joint_ab_v2/)
# =============================================================================

def make_fig6_parameter_scaling() -> None:
    e15 = _load("exp15_scaling_and_search.json")
    e14 = _load("exp14_phase63_results.json")
    sft = e15.get("scaling_sft", {})
    if not all(k in sft for k in ("sft_3m", "sft_10m", "sft_28m")):
        print("Skipping Fig 6 (exp15 scaling_sft incomplete)")
        return

    g10 = e14["models"]["grpo_joint_ab_v2"]
    g28 = e15.get("grpo_28m", {})

    svg = SVGCanvas(
        1040,
        430,
        title="Figure 6: Matched Plain Parameter Scaling Law on data/joint_ab_v2/ (2.95M -> 9.71M -> 28.4M)",
        subtitle="Exact 4,608-step / 8-epoch SFT sweep + Stage-2 Joint GRPO: monotonic ID & Rung-1 scaling vs. fixed-data (18.6M tok) zero-shot transfer sweet spot at 9.71M.",
    )

    x_labels = ["2.95M\n(8l_160d)", "9.71M\n(12l_256d)", "28.4M\n(16l_384d)"]
    svg.legend_row(
        24, 70,
        [
            ("Track-A ID 500 (SFT)", C_BLUE, "line"),
            ("Track-B ID 500 (SFT)", C_TEAL, "line"),
            ("Track-A Rung-1 140 (SFT)", C_PURPLE, "line"),
            ("Track-A OOD 180 (SFT / GRPO)", C_ORANGE, "line"),
            ("Lean 105 (SFT)", C_RED, "dashed"),
        ],
    )

    # Panel A: SFT Scaling Across Core Benchmarks + GRPO Markers
    xm, ym = _draw_axes(
        svg, 65, 102, 420, 255,
        y_min=20, y_max=104, y_ticks=[20, 40, 60, 80, 100], y_fmt=lambda v: f"{v:.0f}%",
        x_labels=["2.95M", "9.71M", "28.4M"],
        title="A. SFT Scaling Curves (with GRPO stars at 9.71M & 28.4M)", y_label="Greedy Pass@1 (%)", x_label="Model Parameters (Plain Transformer)",
    )
    keys = ["sft_3m", "sft_10m", "sft_28m"]
    curves = [
        ("TA ID", C_BLUE, "", [sft[k]["benchmarks"]["track_a_id_500"]["pass@1"] * 100 for k in keys]),
        ("TB ID", C_TEAL, "", [sft[k]["benchmarks"]["track_b_id_500"]["pass@1"] * 100 for k in keys]),
        ("TA R1", C_PURPLE, "", [sft[k]["benchmarks"]["track_a_rung1_140"]["pass@1"] * 100 for k in keys]),
        ("TA OOD", C_ORANGE, "", [sft[k]["benchmarks"]["track_a_ood_180"]["pass@1"] * 100 for k in keys]),
        ("Lean 105", C_RED, "5,3", [sft[k]["lean_105_k1"]["pass@1"] * 100 for k in keys]),
    ]
    for cname, col, dash, vals in curves:
        pts = [(xm(i), ym(v)) for i, v in enumerate(vals)]
        svg.polyline(pts, stroke=col, dash=dash)
        for i, (px, py) in enumerate(pts):
            svg.circle(px, py, 4.0, fill=col)
            if i == 2 or (i == 1 and cname == "Lean 105"):
                dy = -8 if cname in ("TA ID", "TA R1", "Lean 105") else 13
                svg.text(px + (6 if i == 2 else 0), py + dy, f"{vals[i]:.1f}%", cls="val", anchor="start" if i == 2 else "middle", fill=col)

    # Overlay GRPO OOD jump markers at 9.71M and 28.4M
    g10_ood = g10["benchmarks"]["track_a_ood_180"]["pass@1"] * 100
    svg.circle(xm(1), ym(g10_ood), 5.2, fill=C_ORANGE, stroke="#0F172A", sw=1.4)
    svg.text(xm(1) + 8, ym(g10_ood) + 4, f"RL: {g10_ood:.1f}%", cls="val", fill=C_ORANGE)
    if g28 and "benchmarks" in g28:
        g28_ood = g28["benchmarks"]["track_a_ood_180"]["pass@1"] * 100
        svg.circle(xm(2), ym(g28_ood), 5.2, fill=C_ORANGE, stroke="#0F172A", sw=1.4)
        svg.text(xm(2) + 8, ym(g28_ood) + 4, f"RL: {g28_ood:.1f}%", cls="val", fill=C_ORANGE)

    # Panel B: Emergence of Mid-Branch LEARN & Efficiency Frontier
    xm2, ym2 = _draw_axes(
        svg, 560, 102, 200, 255,
        y_min=0, y_max=13, y_ticks=[0, 3, 6, 9, 12], y_fmt=lambda v: f"{v:.0f}",
        x_labels=["2.95M", "9.71M", "28.4M"],
        title="B. Live LEARN Solves (Lean 105)", y_label="Solved via LEARN", x_label="SFT Scale",
    )
    learn_vals = [
        sft["sft_3m"]["lean_105_zero_axiom_audit"]["mid_branch_learn_solved"],
        sft["sft_10m"]["lean_105_zero_axiom_audit"]["mid_branch_learn_solved"],
        sft["sft_28m"]["lean_105_zero_axiom_audit"]["mid_branch_learn_solved"],
    ]
    for i, lv in enumerate(learn_vals):
        cx = xm2(i)
        by = ym2(lv)
        svg.rect(cx - 18, by, 36, ym2(0) - by, fill=C_PURPLE)
        svg.text(cx, by - 5, f"{lv}", cls="val", anchor="middle", fill=C_PURPLE)

    # Panel C: Rollout Latency (ms/tok) & Peak Eval VRAM (GB)
    xm3, ym3 = _draw_axes(
        svg, 825, 102, 190, 255,
        y_min=0, y_max=3.5, y_ticks=[0, 1, 2, 3], y_fmt=lambda v: f"{v:.1f}",
        x_labels=["2.95M", "9.71M", "28.4M"],
        title="C. Latency (ms/tok) & VRAM", y_label="ms/tok / GB", x_label="SFT Scale",
    )
    for i, k in enumerate(keys):
        cx = xm3(i)
        lat = sft[k]["latency_vram"]["ms_per_token"]
        vr = sft[k]["latency_vram"]["peak_eval_vram_gb"]
        svg.rect(cx - 19, ym3(lat), 17, ym3(0) - ym3(lat), fill=C_BLUE)
        svg.rect(cx + 2, ym3(vr), 17, ym3(0) - ym3(vr), fill=C_TEAL)
        svg.text(cx - 10, ym3(lat) - 4, f"{lat:.2f}", cls="note", anchor="middle", fill=C_BLUE)
        svg.text(cx + 10, ym3(vr) - 4, f"{vr:.2f}G", cls="note", anchor="middle", fill=C_TEAL)

    svg.text(
        24, 412,
        "28.4M GRPO hits all-time project highs on Track-A ID (98.6%), Track-B ID (96.2%), and Deep k_fail=4 (99.0%, 0 repeat_wrong); 9.71M remains Pareto-optimal for external Lean 105.",
        cls="note",
    )
    svg.save(FIG_DIR / "fig6_parameter_scaling_law.svg")


# =============================================================================
# Figure 7: External Baselines — 10.87M Looped v3_self vs. Classical & LLMs
# =============================================================================

def make_fig7_external_pareto() -> None:
    e14b = _load("exp14b_v2_search_and_k4.json")
    e15b = _load("exp15b_mask_hardening.json")
    e16 = _load("exp16_classical_baselines.json")
    e17 = _load("exp17_llm_upper_bound.json")
    e21c = _load("exp21c_kv_cache_arm_b_audit.json")

    svg = SVGCanvas(
        1060,
        445,
        title="Figure 7: External Baselines — 10.87M Looped v3_self vs. Classical Solvers & 828x-Larger LLMs",
        subtitle="Matched B=256 kernel-step search (Exp 16, 17, 21c) — 0 external axioms on Lean 105; 0 LLM distillation; 0.44-0.61 GB VRAM for v3_self vs. 7.46 GB for Qwen3.5-9B.",
    )
    svg.legend_row(
        24,
        70,
        [
            ("Uniform Mask Random", C_SLATE, "box"),
            ("Qwen3.5-4B / 9B (local)", C_RED, "box"),
            ("Classical OE / Rule BFS", C_ORANGE, "box"),
            ("v2 Plain GRPO (10M / 28M)", C_PURPLE, "box"),
            ("10.87M Looped v3_self (Flagship)", C_BLUE, "box"),
        ],
    )

    def draw_bars(
        x0: float,
        pw: float,
        title: str,
        x_label: str,
        items: list[tuple[str, float, str]],
        y_label: str = "",
    ) -> None:
        labels = [it[0] for it in items]
        xm, ym = _draw_axes(
            svg,
            x0,
            106,
            pw,
            255,
            y_min=0,
            y_max=105,
            y_ticks=[0, 20, 40, 60, 80, 100],
            y_fmt=lambda v: f"{v:.0f}%",
            x_labels=labels,
            title=title,
            y_label=y_label,
            x_label=x_label,
        )
        bw = min(34.0, (pw / max(1, len(items))) * 0.62)
        for i, (_, pct, col) in enumerate(items):
            cx = xm(i)
            by = ym(pct)
            bh = ym(0) - by
            svg.rect(cx - bw / 2.0, by, bw, bh, fill=col, rx=2.5)
            svg.text(cx, by - 5, f"{pct:.1f}%", cls="val", anchor="middle", fill=col)

    # Panel A: Track-A Frozen OOD (n = 180; Qwen-9B on stratified n = 60)
    ta_items = [
        ("Rand", e16["benchmarks"]["track_a_ood_180"]["random_mask"]["at_budget"]["256"]["pass_rate"] * 100.0, C_SLATE),
        ("Qwen9B*", e17["runs"]["track_a_ood_60"]["qwen35_9b_nothink"]["pass_rate"] * 100.0, C_RED),
        ("OE B256", e16["benchmarks"]["track_a_ood_180"]["classical_budgeted"]["at_budget"]["256"]["pass_rate"] * 100.0, C_ORANGE),
        ("OE 10s", e16["benchmarks"]["track_a_ood_180"]["classical_oe_wallclock"]["at_budget"]["256"]["pass_rate"] * 100.0, C_ORANGE),
        ("v2 10M", e14b["search_benchmarks"]["track_a_ood_180"]["arm_b_ban_escalation"]["at_budget"]["256"]["pass_rate"] * 100.0, C_PURPLE),
        ("v3 11M", e21c["arm_b_full"]["ta_ood_180"]["per_loop"]["at_budget"]["256"]["pass_rate"] * 100.0, C_BLUE),
    ]
    draw_bars(62, 295, "A. Track-A Frozen OOD (n=180)", "Solver (*Qwen9B on n=60)", ta_items, y_label="Solve Rate (%)")

    # Panel B: Real Lean 4 Extended (n = 105, 0 external axioms)
    lean_items = [
        ("Rand", e16["benchmarks"]["lean_extended_105"]["random_mask"]["at_budget"]["256"]["pass_rate"] * 100.0, C_SLATE),
        ("Qwen4B", e17["runs"]["lean_extended_105"]["qwen35_4b_nothink"]["pass_rate"] * 100.0, C_RED),
        ("Qwen9B", e17["runs"]["lean_extended_105"]["qwen35_9b_nothink"]["pass_rate"] * 100.0, C_RED),
        ("v2 28M", e15b["search_lean_105"]["grpo_28m_v2"]["arm_b_ban_escalation"]["at_budget"]["256"]["pass_rate"] * 100.0, C_PURPLE),
        ("RuleBFS", e16["benchmarks"]["lean_extended_105"]["classical_bfs"]["at_budget"]["256"]["pass_rate"] * 100.0, C_ORANGE),
        ("v3 11M", e21c["arm_b_full"]["lean_105"]["shared_last"]["at_budget"]["256"]["pass_rate"] * 100.0, C_BLUE),
    ]
    draw_bars(405, 295, "B. Real Lean 4 Extended (n=105, 0 ax)", "Solver (all 0 external axioms)", lean_items)

    # Panel C: LLVM / Souper BV (n = 52)
    souper_items = [
        ("Rand", e16["benchmarks"]["souper_52"]["random_mask"]["at_budget"]["256"]["pass_rate"] * 100.0, C_SLATE),
        ("Qwen4B", e17["runs"]["souper_52"]["qwen35_4b_nothink"]["pass_rate"] * 100.0, C_RED),
        ("Qwen9B", e17["runs"]["souper_52"]["qwen35_9b_nothink"]["pass_rate"] * 100.0, C_RED),
        ("v2 10M", e14b["search_benchmarks"]["souper_52"]["arm_b_ban_escalation"]["at_budget"]["256"]["pass_rate"] * 100.0, C_PURPLE),
        ("v3 11M", e21c["arm_b_full"]["souper_52"]["per_loop"]["at_budget"]["256"]["pass_rate"] * 100.0, C_BLUE),
        ("OE B256", e16["benchmarks"]["souper_52"]["classical_budgeted"]["at_budget"]["256"]["pass_rate"] * 100.0, C_ORANGE),
    ]
    draw_bars(748, 295, "C. LLVM / Souper BV (n=52)", "Solver (OE 10s = 90.4%)", souper_items)

    svg.text(
        24,
        426,
        "10.87M Looped v3_self dominates Track-A OOD (168/180 vs. 55/180 OE 10s, p<1e-16) and Lean 105 (80/105 vs. 71/105 Rule BFS & 25/105 Qwen3.5-9B); on Souper 52/520, <100ms OE + v3_self hybrid reaches 43/52 & 238/520.",
        cls="note",
    )
    svg.save(FIG_DIR / "fig7_external_pareto_classical_vs_llm.svg")


# =============================================================================
# Figure 8: Looped KV-Cache Asymmetry (Exp 21c) & From-Scratch Flywheel
# =============================================================================

def make_fig8_kv_and_flywheel() -> None:
    e14b = _load("exp14b_v2_search_and_k4.json")
    e15b = _load("exp15b_mask_hardening.json")
    e18 = _load("exp18_looped_depth.json")
    e20 = _load("exp20_v3_flywheel_and_lemmas.json")
    e21c = _load("exp21c_kv_cache_arm_b_audit.json")

    svg = SVGCanvas(
        1060,
        445,
        title="Figure 8: Looped KV-Cache Track Asymmetry (Exp 21c) & Pure From-Scratch Flywheel Progression",
        subtitle="Left: per_loop vs. shared_last KV caching across Track A & B (10.87M v3_self). Right: B=256 Arm B lift across v2 -> v3_self -> post-Exp 21b/c (zero LLM distillation).",
    )

    # Panel A: per_loop vs. shared_last KV-Cache Asymmetry
    svg.legend_row(
        24,
        70,
        [
            ("per_loop KV (Track-A default)", C_BLUE, "box"),
            ("shared_last KV (Lean default)", C_TEAL, "box"),
            ("Track-A OOD 180", C_ORANGE, "line"),
            ("Lean 105 (0 ax)", C_BLUE, "line"),
            ("LLVM / Souper 52", C_PURPLE, "dashed"),
        ],
    )

    s520_c3 = e21c["souper520_hard"]["per_tier_b64"]["cost_ge3_bithacks_ite"]
    kv_slices = [
        (
            "TA OOD\nB=64",
            e21c["arm_b_full"]["ta_ood_180"]["per_loop"]["at_budget"]["64"]["pass_rate"] * 100.0,
            e21c["arm_b_full"]["ta_ood_180"]["shared_last"]["at_budget"]["64"]["pass_rate"] * 100.0,
            "p=0.035",
        ),
        (
            "TA OOD\nB=256",
            e21c["arm_b_full"]["ta_ood_180"]["per_loop"]["at_budget"]["256"]["pass_rate"] * 100.0,
            e21c["arm_b_full"]["ta_ood_180"]["shared_last"]["at_budget"]["256"]["pass_rate"] * 100.0,
            "0.61/0.39G",
        ),
        (
            "Souper\nc>=3 B=64",
            (s520_c3["per_loop_b64"] / s520_c3["n"]) * 100.0,
            (s520_c3["shared_last_b64"] / s520_c3["n"]) * 100.0,
            "p=5.8e-11!",
        ),
        (
            "Lean 105\nB=256",
            e21c["arm_b_full"]["lean_105"]["per_loop"]["at_budget"]["256"]["pass_rate"] * 100.0,
            e21c["arm_b_full"]["lean_105"]["shared_last"]["at_budget"]["256"]["pass_rate"] * 100.0,
            "1.14/0.44G",
        ),
    ]
    xm1, ym1 = _draw_axes(
        svg,
        62,
        106,
        435,
        255,
        y_min=0,
        y_max=108,
        y_ticks=[0, 20, 40, 60, 80, 100],
        y_fmt=lambda v: f"{v:.0f}%",
        x_labels=[s[0].replace("\n", " ") for s in kv_slices],
        title="A. Looped KV-Cache Asymmetry (Exp 21c)",
        y_label="Solve Rate (%)",
        x_label="Benchmark & Search Budget",
    )
    for i, (_, pl_pct, sl_pct, tag) in enumerate(kv_slices):
        cx = xm1(i)
        bw = 26.0
        svg.rect(cx - bw - 2, ym1(pl_pct), bw, ym1(0) - ym1(pl_pct), fill=C_BLUE, rx=2.0)
        svg.rect(cx + 2, ym1(sl_pct), bw, ym1(0) - ym1(sl_pct), fill=C_TEAL, rx=2.0)
        svg.text(cx - bw / 2 - 2, ym1(pl_pct) - 5, f"{pl_pct:.1f}%", cls="val", anchor="middle", fill=C_BLUE)
        svg.text(cx + bw / 2 + 2, ym1(sl_pct) - 5, f"{sl_pct:.1f}%", cls="val", anchor="middle", fill=C_TEAL)
        top_y = min(ym1(pl_pct), ym1(sl_pct)) - 19
        svg.text(cx, max(118.0, top_y), tag, cls="note", anchor="middle", fill=C_RED if "!" in tag else C_MUTED)

    # Panel B: Pure From-Scratch Flywheel Progression (Arm B, B=256)
    stages = ["v2 Plain\n10M", "v2 Looped\n11M", "v3_self\n11M", "v3_self\n+21b/c"]
    xm2, ym2 = _draw_axes(
        svg,
        565,
        106,
        470,
        255,
        y_min=15,
        y_max=104,
        y_ticks=[20, 40, 60, 80, 100],
        y_fmt=lambda v: f"{v:.0f}%",
        x_labels=[s.replace("\n", " ") for s in stages],
        title="B. Pure From-Scratch Flywheel Trajectory (Arm B, B=256)",
        y_label="Solve Rate (%)",
        x_label="Training & Verification Milestone",
    )
    e20_s = e20["evals"]["grpo_v3_self_looped_10m"]["search"]
    fly_curves = [
        (
            "TA OOD",
            C_ORANGE,
            "",
            [
                e14b["search_benchmarks"]["track_a_ood_180"]["arm_b_ban_escalation"]["at_budget"]["256"]["pass_rate"] * 100.0,
                e18["search_looped_arm_b"]["track_a_ood_180__adapt_R2_to_R6"]["at_budget"]["256"]["pass_rate"] * 100.0,
                e20_s["arm_b_ta_ood_180"]["at_budget"]["256"]["pass_rate"] * 100.0,
                e21c["arm_b_full"]["ta_ood_180"]["per_loop"]["at_budget"]["256"]["pass_rate"] * 100.0,
            ],
        ),
        (
            "Lean 105",
            C_BLUE,
            "",
            [
                e15b["search_lean_105"]["grpo_10m_v2"]["arm_b_ban_escalation"]["at_budget"]["256"]["pass_rate"] * 100.0,
                e18["search_looped_arm_b"]["lean_extended_105__adapt_R2_to_R6"]["at_budget"]["256"]["pass_rate"] * 100.0,
                e20_s["arm_b_lean_105"]["at_budget"]["256"]["pass_rate"] * 100.0,
                e21c["arm_b_full"]["lean_105"]["shared_last"]["at_budget"]["256"]["pass_rate"] * 100.0,
            ],
        ),
        (
            "Souper 52",
            C_PURPLE,
            "5,3",
            [
                e14b["search_benchmarks"]["souper_52"]["arm_b_ban_escalation"]["at_budget"]["256"]["pass_rate"] * 100.0,
                e18["search_looped_arm_b"]["souper_52__R4"]["at_budget"]["256"]["pass_rate"] * 100.0,
                e20_s["arm_b_souper_52"]["at_budget"]["256"]["pass_rate"] * 100.0,
                e21c["arm_b_full"]["souper_52"]["per_loop"]["at_budget"]["256"]["pass_rate"] * 100.0,
            ],
        ),
    ]
    for cname, col, dash, vals in fly_curves:
        pts = [(xm2(i), ym2(v)) for i, v in enumerate(vals)]
        svg.polyline(pts, stroke=col, dash=dash)
        for i, (px, py) in enumerate(pts):
            svg.circle(px, py, 4.2, fill=col)
            if cname == "TA OOD":
                dy = 15 if i <= 1 else -9
            elif cname == "Lean 105":
                dy = -9 if i <= 1 else 15
            else:
                dy = 15
            svg.text(px, py + dy, f"{vals[i]:.1f}%", cls="val", anchor="middle", fill=col)

    svg.text(
        24,
        426,
        "Operational rule: default per_loop on Track A (+35/-0 on Souper 520 cost>=3, p=5.8e-11) and shared_last on Lean 4 (exact 80/105 parity at 2.6x lower VRAM). Flywheel + Exp 21b/c lifts all 3 OOD suites.",
        cls="note",
    )
    svg.save(FIG_DIR / "fig8_kv_cache_asymmetry_and_flywheel.svg")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_depth_scaling()
    make_fig2_wit_pareto()
    make_fig3_mudd_xsa()
    make_fig4_joint_transfer_and_controls()
    make_fig5_test_time_search()
    make_fig6_parameter_scaling()
    make_fig7_external_pareto()
    make_fig8_kv_and_flywheel()
    print(f"Generated 8 SVG figures in {FIG_DIR}:")
    for p in sorted(FIG_DIR.glob("*.svg")):
        print(f"  {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
