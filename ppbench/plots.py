"""Figures, drawn only from measured data.

Every figure here is produced from results.csv / passes_*.json. Nothing is
simulated: the one modelled quantity that appears (the predicted makespan) is
always plotted *against* its measurement so the reader can see the gap.

Palette: Okabe-Ito derived, checked for colour-vision-deficiency separation
(protan/deutan/tritan dE >= 8, normal-vision dE >= 15) on a light surface.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "1F1B": "#0072B2",
    "Interleaved1F1B": "#56B4E9",
    "LoopedBFS": "#009E73",
    "InterleavedZeroBubble": "#E69F00",
    "ZBVZeroBubble": "#D55E00",
    "GPipe": "#CC79A7",
}
ORDER = ["GPipe", "1F1B", "LoopedBFS", "Interleaved1F1B",
         "InterleavedZeroBubble", "ZBVZeroBubble"]
MARKERS = {"GPipe": "s", "1F1B": "o", "LoopedBFS": "^", "Interleaved1F1B": "v",
           "InterleavedZeroBubble": "D", "ZBVZeroBubble": "P"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.edgecolor": "#9aa0a6", "axes.linewidth": 0.8,
    "xtick.color": "#5f6368", "ytick.color": "#5f6368",
    "figure.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def _num(rows, key):
    return [r for r in rows if isinstance(r.get(key), (int, float))
            and not (isinstance(r[key], float) and math.isnan(r[key]))]


def fig_pass_breakdown(profiles: List[Dict], out: Path):
    """Measured T_F / T_B / T_W per stage shape, against the zero-bubble line."""
    good = [p for p in profiles if p.get("trustworthy")]
    if not good:
        return None
    good = sorted(good, key=lambda p: (p["d_model"], p["n_blocks_in_stage"],
                                       p["micro_batch_size"]))
    labels = [f"{p['model']}\n{p['n_blocks_in_stage']}L mb{p['micro_batch_size']}"
              for p in good]
    TF = np.array([p["T_F_ms"] for p in good])
    TB = np.array([p["T_B_ms"] for p in good])
    TW = np.array([p["T_W_ms"] for p in good])
    x = np.arange(len(good))

    fig, ax = plt.subplots(figsize=(max(6.4, 0.85 * len(good) + 2), 4.0))
    ax.bar(x, TF, 0.6, label="$T_F$ forward", color="#0072B2")
    ax.bar(x, TB, 0.6, bottom=TF, label="$T_B$ input-grad", color="#56B4E9")
    ax.bar(x, TW, 0.6, bottom=TF + TB, label="$T_W$ weight-grad", color="#E69F00")
    ax.plot(x, (TF + TB) / 2.0, ls="--", lw=1.6, color="#D55E00", marker="_",
            ms=14, label=r"zero-bubble threshold $(T_F{+}T_B)/2$")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Time per microbatch (ms)")
    ax.set_title("Measured per-pass cost of one pipeline stage", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(False)
    p = out / "fig_pass_breakdown.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_w_vs_threshold(profiles: List[Dict], out: Path):
    """Measured w = T_W/T_B against w* = (1+r)/(2r): does zero bubble exist here?"""
    good = [p for p in profiles if p.get("trustworthy")]
    if not good:
        return None
    r = np.array([p["r_TB_over_TF"] for p in good])
    w = np.array([p["w_TW_over_TB"] for p in good])
    feas = np.array([p["zero_bubble_feasible"] for p in good])

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    rr = np.linspace(max(0.3, r.min() * 0.8), max(2.6, r.max() * 1.2), 300)
    ax.plot(rr, (1 + rr) / (2 * rr), color="#D55E00", lw=2.0,
            label=r"$w^\ast=(1+r)/(2r)$  (zero-bubble boundary)")
    ax.fill_between(rr, (1 + rr) / (2 * rr), 1.6, color="#D55E00", alpha=0.07)
    ax.scatter(r[~feas], w[~feas], s=52, color="#0072B2", zorder=3,
               label="measured: zero bubble NOT attainable")
    if feas.any():
        ax.scatter(r[feas], w[feas], s=52, color="#009E73", marker="D", zorder=3,
                   label="measured: zero bubble attainable")
    ax.scatter([1.0], [1.0], s=90, marker="*", color="#5f6368", zorder=4,
               label="equal-time assumption of the literature")
    ax.set_xlabel(r"$r = T_B/T_F$ (measured)")
    ax.set_ylabel(r"$w = T_W/T_B$ (measured)")
    ax.set_ylim(0, 1.6)
    ax.set_title("Where real kernels sit relative to the zero-bubble condition",
                 fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    p = out / "fig_zero_bubble_condition.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_throughput(rows: List[Dict], out: Path):
    rows = _num(rows, "rel_throughput_vs_1F1B")
    if not rows:
        return None
    ms = sorted({r["n_microbatches"] for r in rows})
    scheds = [s for s in ORDER if any(r["schedule"] == s for r in rows)]
    x = np.arange(len(ms))
    width = 0.8 / max(len(scheds), 1)

    fig, ax = plt.subplots(figsize=(max(6.4, 1.6 * len(ms) + 2), 4.0))
    for i, s in enumerate(scheds):
        ys = []
        for m in ms:
            hit = [r for r in rows if r["schedule"] == s and r["n_microbatches"] == m]
            ys.append(hit[0]["rel_throughput_vs_1F1B"] if hit else np.nan)
        ax.bar(x + i * width - 0.4 + width / 2, ys, width * 0.92,
               label=s, color=COLORS.get(s, "#888"))
    ax.axhline(1.0, color="#5f6368", lw=1.0, ls=":")
    ax.set_xticks(x, [str(m) for m in ms])
    ax.set_xlabel("Microbatches $m$")
    ax.set_ylabel("Throughput relative to 1F1B (measured)")
    ax.set_title("Measured throughput, real GPUs, real corpus", fontsize=11)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(False)
    p = out / "fig_throughput_measured.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_bubble_vs_m(rows: List[Dict], out: Path):
    rows = _num(rows, "measured_bubble_fraction")
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for s in ORDER:
        sel = sorted([r for r in rows if r["schedule"] == s],
                     key=lambda r: r["n_microbatches"])
        if not sel:
            continue
        ax.plot([r["n_microbatches"] for r in sel],
                [r["measured_bubble_fraction"] for r in sel],
                marker=MARKERS.get(s, "o"), ms=5, lw=1.8,
                color=COLORS.get(s, "#888"), label=s)
    ax.set_xlabel("Microbatches $m$")
    ax.set_ylabel("Bubble fraction (measured)")
    ax.set_title("Measured bubble fraction versus microbatch count", fontsize=11)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    p = out / "fig_bubble_measured.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_pred_vs_meas(rows: List[Dict], out: Path):
    rows = [r for r in _num(rows, "pred_makespan_ms")
            if isinstance(r.get("step_ms_median"), (int, float))]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    for s in ORDER:
        sel = [r for r in rows if r["schedule"] == s]
        if not sel:
            continue
        ax.scatter([r["step_ms_median"] for r in sel],
                   [r["pred_makespan_ms"] for r in sel],
                   s=44, color=COLORS.get(s, "#888"),
                   marker=MARKERS.get(s, "o"), label=s, zorder=3)
    lo = min(min(r["step_ms_median"] for r in rows),
             min(r["pred_makespan_ms"] for r in rows)) * 0.9
    hi = max(max(r["step_ms_median"] for r in rows),
             max(r["pred_makespan_ms"] for r in rows)) * 1.1
    ax.plot([lo, hi], [lo, hi], ls="--", color="#5f6368", lw=1.0, label="y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Measured step time (ms)")
    ax.set_ylabel("Predicted makespan from measured $T_F,T_B,T_W$ (ms)")
    ax.set_title("Closed form vs wall clock", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    p = out / "fig_pred_vs_measured.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_memory(rows: List[Dict], out: Path):
    rows = _num(rows, "peak_mem_bytes_max")
    if not rows:
        return None
    ms = sorted({r["n_microbatches"] for r in rows})
    m = ms[len(ms) // 2]
    sel = [r for r in rows if r["n_microbatches"] == m]
    sel = sorted(sel, key=lambda r: ORDER.index(r["schedule"])
                 if r["schedule"] in ORDER else 99)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    vals = [r["peak_mem_bytes_max"] / 2**30 for r in sel]
    bars = ax.bar(range(len(sel)), vals,
                  color=[COLORS.get(r["schedule"], "#888") for r in sel], width=0.62)
    ax.set_xticks(range(len(sel)), [r["schedule"] for r in sel],
                  rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Peak allocated memory (GiB)")
    ax.set_title(f"Measured peak memory, worst rank ($m={m}$)", fontsize=11)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.01, f"{v:.2f}",
                ha="center", fontsize=8)
    ax.set_axisbelow(True)
    ax.xaxis.grid(False)
    p = out / "fig_memory_measured.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def make_all(rows: List[Dict], profiles: List[Dict], out: Path) -> List[Path]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for fn, args in [(fig_pass_breakdown, (profiles,)),
                     (fig_w_vs_threshold, (profiles,)),
                     (fig_throughput, (rows,)),
                     (fig_bubble_vs_m, (rows,)),
                     (fig_pred_vs_meas, (rows,)),
                     (fig_memory, (rows,))]:
        try:
            p = fn(*args, out)
            if p:
                made.append(p)
        except Exception as e:                       # one bad figure != no figures
            print(f"[warn] {fn.__name__}: {type(e).__name__}: {e}")
    return made
