#!/usr/bin/env python3
"""Analysis and figures for the CPU measurement campaign.

Consumes results_cpu/op_level.jsonl (+ the block-level file, if present) and
the published A100 profiles, and emits:

    results_cpu/analysis.json   every statistic the manuscript quotes
    figures_cpu/*.png           the figures

Nothing here is fitted to make a point come out; where a model is fitted, the
fit statistic is reported alongside the alternative it is being compared to.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Published profiles, Qi et al., ICLR 2024, Appendix D, Table 9 (A100 SXM 80GB).
QI = [
    ("1.5B", 2304, 1024, 8, 24, 18.522, 18.086, 9.337, 0.601),
    ("1.5B", 2304, 1024, 8, 32, 18.513, 18.086, 9.331, 0.626),
    ("1.5B", 2304, 1024, 8, 64, 18.546, 18.097, 9.321, 0.762),
    ("6.2B", 4096, 1024, 8, 24, 29.718, 29.444, 19.927, 0.527),
    ("6.2B", 4096, 1024, 8, 32, 29.802, 29.428, 19.530, 0.577),
    ("6.2B", 4096, 1024, 8, 64, 29.935, 29.621, 19.388, 0.535),
    ("14.6B", 5120, 1024, 16, 48, 11.347, 11.248, 8.132, 0.377),
    ("14.6B", 5120, 1024, 16, 64, 11.307, 11.254, 8.101, 0.379),
    ("14.6B", 5120, 1024, 16, 128, 11.325, 11.308, 8.109, 0.378),
    ("28.3B", 6144, 1024, 32, 96, 10.419, 10.207, 7.715, 0.408),
    ("28.3B", 6144, 1024, 32, 128, 10.408, 10.204, 7.703, 0.408),
    ("28.3B", 6144, 1024, 32, 256, 10.402, 10.248, 7.698, 0.460),
]

COL = {"1F1B": "#0072B2", "a": "#56B4E9", "b": "#009E73",
       "c": "#E69F00", "d": "#D55E00", "e": "#CC79A7"}
DCOL = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.edgecolor": "#9aa0a6", "axes.linewidth": 0.8,
    "xtick.color": "#5f6368", "ytick.color": "#5f6368",
    "figure.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def ols(xs, ys):
    n = len(xs)
    mx, my = st.fmean(xs), st.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    # standard error of the slope
    se = math.sqrt(ss_res / (n - 2) / sxx) if n > 2 and sxx else float("nan")
    return {"intercept": a, "slope": b, "r2": r2, "slope_se": se, "n": n}


def qi_rows():
    out = []
    for name, d, S, p, m, TF, TB, TW, TC in QI:
        r = TB / TF
        w = TW / TB
        ws = (1 + r) / (2 * r)
        out.append({"model": name, "d_model": d, "seq_len": S, "p": p, "m": m,
                    "T_F_ms": TF, "T_B_ms": TB, "T_W_ms": TW, "T_comm_ms": TC,
                    "r_TB_over_TF": r, "w_TW_over_TB": w, "w_star": ws,
                    "headroom": w / ws, "zero_bubble_feasible": bool(w >= ws),
                    "S_over_d": S / d, "inv_w": 1 / w,
                    "residual_bubble_ZBH2": _resid(p, m, TF, TB, TW)})
    return out


def _resid(p, m, TF, TB, TW):
    C = TF + TB + TW
    idle = max((p - 1) * (TF + TB - 2 * TW), 0.0)
    return idle / (m * C + idle)


def load(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


# ----------------------------------------------------------------- figures
def fig_w_vs_shape(rows, qi, out, trust):
    """The headline: w against S/d, with the feasibility boundary."""
    fp32 = [r for r in rows if r["dtype"] == "fp32"]
    ds = sorted({r["d_model"] for r in fp32})
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for i, d in enumerate(ds):
        sel = sorted([r for r in fp32 if r["d_model"] == d],
                     key=lambda r: r["seq_len"] / r["d_model"])
        ax.plot([r["seq_len"] / r["d_model"] for r in sel],
                [r["w_TW_over_TB"] for r in sel],
                marker="o", ms=5, lw=1.6, color=DCOL[i % len(DCOL)],
                label=f"$d$ = {d}")
    ax.scatter([r["S_over_d"] for r in qi], [r["w_TW_over_TB"] for r in qi],
               marker="*", s=150, color="#202124", zorder=5,
               label="A100, published [Qi et al.]")
    ws = [r["w_star"] for r in fp32]
    ax.axhspan(min(ws), max(ws), color="#D55E00", alpha=0.10)
    ax.axhline(st.median(ws), color="#D55E00", lw=1.8, ls="--",
               label=r"feasibility threshold $w^\ast$")
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"$S/d$  (sequence length / hidden size)")
    ax.set_ylabel(r"$w = T_W/T_B$ (measured)")
    ax.set_title("Zero bubble needs $w \\geq w^\\ast$. Measured $w$ falls as $S/d$ grows.",
                 fontsize=11)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    p = out / "fig1_w_vs_shape.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_structural(rows, qi, out, fits):
    """1/w linear in S/d -- the form the operation counts predict."""
    fp32 = [r for r in rows if r["dtype"] == "fp32"]
    x = [r["seq_len"] / r["d_model"] for r in fp32]
    y = [1 / r["w_TW_over_TB"] for r in fp32]
    f = fits["inv_w_vs_S_over_d"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax = axes[0]
    ax.scatter(x, y, s=42, color="#0072B2", label="CPU, this work", zorder=3)
    ax.scatter([r["S_over_d"] for r in qi], [r["inv_w"] for r in qi],
               marker="*", s=140, color="#202124", zorder=4, label="A100, published")
    xx = np.linspace(0, max(x) * 1.05, 50)
    ax.plot(xx, f["intercept"] + f["slope"] * xx, color="#D55E00", lw=2,
            label=f"fit: $1/w$ = {f['intercept']:.2f} + {f['slope']:.2f}·$S/d$\n$R^2$ = {f['r2']:.3f}")
    ax.set_xlabel("$S/d$")
    ax.set_ylabel("$1/w$")
    ax.set_title("Predicted form: $1/w$ is linear in $S/d$", fontsize=11)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    g = fits["attn_share_vs_S_over_d"]
    ax.scatter(x, [r["B_attention_share"] for r in fp32], s=42, color="#009E73",
               zorder=3)
    ax.plot(xx, g["intercept"] + g["slope"] * xx, color="#D55E00", lw=2,
            label=f"fit $R^2$ = {g['r2']:.3f}")
    ax.set_xlabel("$S/d$")
    ax.set_ylabel("attention share of $T_B$")
    ax.set_title("The mechanism: attention backward loads $B$, never $W$",
                 fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    p = out / "fig2_structural.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_kernel_efficiency(rows, out):
    """wgrad vs dgrad at identical FLOPs: pure kernel efficiency."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for dt, c, mk in [("fp32", "#0072B2", "o"), ("bf16", "#D55E00", "D")]:
        sel = [r for r in rows if r["dtype"] == dt]
        if not sel:
            continue
        ax.scatter([r["d_model"] for r in sel],
                   [r["wgrad_over_dgrad"] for r in sel],
                   s=44, color=c, marker=mk, label=dt, zorder=3, alpha=0.85)
    ax.axhline(1.0, color="#5f6368", lw=1.2, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("hidden size $d$")
    ax.set_ylabel(r"$T_{wgrad} / T_{dgrad}$")
    ax.set_title("Identical FLOPs, different cost: the two backward GEMMs\n"
                 "do not run at the same efficiency", fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    p = out / "fig3_kernel_efficiency.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_precision(rows, out):
    """fp32 vs bf16 on the same shapes."""
    pairs = {}
    for r in rows:
        k = (r["d_model"], r["seq_len"], r["micro_batch_size"], r["ff_mult"],
             r["n_head"])
        pairs.setdefault(k, {})[r["dtype"]] = r
    both = [(k, v) for k, v in pairs.items() if "fp32" in v and "bf16" in v]
    if not both:
        return None
    both.sort(key=lambda kv: (kv[0][0], kv[0][1]))
    labels = [f"d{k[0]}\nS{k[1]}" for k, _ in both]
    xw = np.arange(len(both))
    fig, ax = plt.subplots(figsize=(max(6.0, 1.1 * len(both) + 2), 4.0))
    ax.bar(xw - 0.19, [v["fp32"]["w_TW_over_TB"] for _, v in both], 0.36,
           label="fp32", color="#0072B2")
    ax.bar(xw + 0.19, [v["bf16"]["w_TW_over_TB"] for _, v in both], 0.36,
           label="bf16", color="#D55E00")
    ax.plot(xw, [v["fp32"]["w_star"] for _, v in both], ls="--", lw=1.6,
            color="#202124", marker="_", ms=18,
            label=r"$w^\ast$ (threshold)")
    ax.set_xticks(xw, labels, fontsize=8)
    ax.set_ylabel(r"$w = T_W/T_B$")
    ax.set_title("Lower precision moves configurations AWAY from feasibility",
                 fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(False)
    p = out / "fig4_precision.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_feasibility_map(rows, qi, out):
    """Headroom w/w* over the (d, S) grid."""
    fp32 = [r for r in rows if r["dtype"] == "fp32" and r["ff_mult"] == 4
            and r["n_head"] == max(1, r["d_model"] // 64)]
    ds = sorted({r["d_model"] for r in fp32})
    ss = sorted({r["seq_len"] for r in fp32})
    Z = np.full((len(ss), len(ds)), np.nan)
    for r in fp32:
        Z[ss.index(r["seq_len"]), ds.index(r["d_model"])] = r["headroom"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="RdYlGn",
                   vmin=0.4, vmax=1.4)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(r"headroom $w/w^\ast$   ($\geq 1$ = zero bubble attainable)")
    ax.set_xticks(range(len(ds)), [str(d) for d in ds])
    ax.set_yticks(range(len(ss)), [str(s) for s in ss])
    ax.set_xlabel("hidden size $d$")
    ax.set_ylabel("sequence length $S$")
    ax.set_title("Feasibility of zero bubble across transformer shapes (CPU, fp32)",
                 fontsize=11)
    ax.grid(False)
    for i in range(len(ss)):
        for j in range(len(ds)):
            if not np.isnan(Z[i, j]):
                ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center",
                        fontsize=8,
                        color="#202124" if 0.6 < Z[i, j] < 1.25 else "white")
    p = out / "fig5_feasibility_map.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_protocol(op_rows, block_rows, out):
    """Why the subtraction protocol fails where it matters."""
    if not block_rows:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.scatter([r["w_TW_over_TB"] for r in block_rows],
               [r["cross_trial_spread"] for r in block_rows],
               s=44, color="#D55E00", marker="D", zorder=3,
               label="block-level (subtraction)")
    ax.scatter([r["w_TW_over_TB"] for r in op_rows],
               [max(r["spread_F"], r["spread_B"], r["spread_W"])
                for r in op_rows],
               s=40, color="#0072B2", zorder=3, label="operation-level")
    ax.set_yscale("log")
    ax.set_xlabel(r"measured $w = T_W/T_B$")
    ax.set_ylabel("relative measurement spread")
    ax.set_title("The subtraction protocol degrades exactly where $w$ is small",
                 fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    p = out / "fig6_protocol.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser("cpu_analysis")
    ap.add_argument("--results", default="results_cpu")
    ap.add_argument("--figures", default="figures_cpu")
    ap.add_argument("--trust", type=float, default=0.30,
                    help="weighted-spread threshold for a trusted row")
    a = ap.parse_args()

    res, figs = Path(a.results), Path(a.figures)
    figs.mkdir(parents=True, exist_ok=True)

    op = load(res / "op_level.jsonl")
    block = load(res / "cpu_sweep.jsonl")
    if not op:
        sys.exit(f"no op_level.jsonl in {res}/ -- run scripts/06_op_level.py")
    for r in op:
        r["trust"] = max(r["spread_F"], r["spread_B"], r["spread_W"]) <= a.trust
    qi = qi_rows()

    fp32 = [r for r in op if r["dtype"] == "fp32"]
    fits = {
        "inv_w_vs_S_over_d": ols([r["seq_len"] / r["d_model"] for r in fp32],
                                 [1 / r["w_TW_over_TB"] for r in fp32]),
        "w_vs_S_over_d": ols([r["seq_len"] / r["d_model"] for r in fp32],
                             [r["w_TW_over_TB"] for r in fp32]),
        "attn_share_vs_S_over_d": ols([r["seq_len"] / r["d_model"] for r in fp32],
                                      [r["B_attention_share"] for r in fp32]),
    }
    # the same fit restricted to trusted rows, as a robustness check
    tr = [r for r in fp32 if r["trust"]]
    if len(tr) > 3:
        fits["inv_w_vs_S_over_d_trusted_only"] = ols(
            [r["seq_len"] / r["d_model"] for r in tr],
            [1 / r["w_TW_over_TB"] for r in tr])

    def summ(sel, name):
        if not sel:
            return None
        ws = sorted(r["w_TW_over_TB"] for r in sel)
        hs = sorted(r["headroom"] for r in sel)
        return {"name": name, "n": len(sel),
                "w_min": ws[0], "w_max": ws[-1], "w_median": st.median(ws),
                "headroom_min": hs[0], "headroom_max": hs[-1],
                "headroom_median": st.median(hs),
                "n_feasible": sum(1 for r in sel if r["zero_bubble_feasible"])}

    pairs = {}
    for r in op:
        k = (r["d_model"], r["seq_len"], r["micro_batch_size"], r["ff_mult"],
             r["n_head"])
        pairs.setdefault(k, {})[r["dtype"]] = r
    prec = [(v["fp32"], v["bf16"]) for v in pairs.values()
            if "fp32" in v and "bf16" in v]
    prec_drop = [(f["w_TW_over_TB"] - b["w_TW_over_TB"]) / f["w_TW_over_TB"]
                 for f, b in prec] if prec else []

    wg = [r["wgrad_over_dgrad"] for r in op]
    out = {
        "n_op_configs": len(op),
        "n_block_configs": len(block),
        "trust_threshold": a.trust,
        "n_trusted": sum(1 for r in op if r["trust"]),
        "all": summ(op, "all CPU configurations"),
        "fp32": summ([r for r in op if r["dtype"] == "fp32"], "fp32"),
        "bf16": summ([r for r in op if r["dtype"] == "bf16"], "bf16"),
        "long_seq": summ([r for r in op if r["seq_len"] >= 512],
                         "S >= 512 (LLM regime)"),
        "trusted": summ([r for r in op if r["trust"]], "trusted only"),
        "qi": {"n": len(qi),
               "n_feasible": sum(1 for r in qi if r["zero_bubble_feasible"]),
               "w_min": min(r["w_TW_over_TB"] for r in qi),
               "w_max": max(r["w_TW_over_TB"] for r in qi),
               "headroom_min": min(r["headroom"] for r in qi),
               "headroom_max": max(r["headroom"] for r in qi),
               "residual_bubble_min": min(r["residual_bubble_ZBH2"] for r in qi),
               "residual_bubble_max": max(r["residual_bubble_ZBH2"] for r in qi),
               "rows": qi},
        "fits": fits,
        "kernel_efficiency": {"wgrad_over_dgrad_min": min(wg),
                              "wgrad_over_dgrad_max": max(wg),
                              "wgrad_over_dgrad_median": st.median(wg),
                              "spread_pct": 100 * (max(wg) - min(wg))},
        "precision": {"n_pairs": len(prec),
                      "relative_w_drop_median": st.median(prec_drop) if prec_drop else None,
                      "relative_w_drop_min": min(prec_drop) if prec_drop else None,
                      "relative_w_drop_max": max(prec_drop) if prec_drop else None},
        "protocol": {
            "block_untrusted_frac": (sum(1 for r in block
                                         if not r.get("trustworthy")) / len(block))
            if block else None,
            "op_untrusted_frac": sum(1 for r in op if not r["trust"]) / len(op),
        },
    }
    (res / "analysis.json").write_text(json.dumps(out, indent=2))
    print(f"[write] {res/'analysis.json'}")

    made = []
    for fn, args in [(fig_w_vs_shape, (op, qi, figs, a.trust)),
                     (fig_structural, (op, qi, figs, fits)),
                     (fig_kernel_efficiency, (op, figs)),
                     (fig_precision, (op, figs)),
                     (fig_feasibility_map, (op, qi, figs)),
                     (fig_protocol, (op, block, figs))]:
        try:
            p = fn(*args)
            if p:
                made.append(p)
        except Exception as e:
            print(f"[warn] {fn.__name__}: {type(e).__name__}: {e}")
    print(f"[write] {len(made)} figures -> {figs}/")

    s = out
    print("\n--- headline ---")
    print(f"  CPU configurations      : {s['n_op_configs']}  "
          f"({s['n_trusted']} trusted at spread <= {a.trust})")
    print(f"  measured w (all)        : {s['all']['w_min']:.3f} .. "
          f"{s['all']['w_max']:.3f}  (median {s['all']['w_median']:.3f})")
    print(f"  zero bubble feasible    : {s['all']['n_feasible']}/{s['all']['n']} "
          f"overall; {s['long_seq']['n_feasible']}/{s['long_seq']['n']} at S >= 512")
    print(f"  published A100 profiles : {s['qi']['n_feasible']}/{s['qi']['n']} "
          f"feasible, headroom {s['qi']['headroom_min']:.2f}..{s['qi']['headroom_max']:.2f}")
    print(f"  1/w = {fits['inv_w_vs_S_over_d']['intercept']:.3f} + "
          f"{fits['inv_w_vs_S_over_d']['slope']:.3f}·S/d   "
          f"R2={fits['inv_w_vs_S_over_d']['r2']:.3f}  "
          f"(vs R2={fits['w_vs_S_over_d']['r2']:.3f} for w linear in S/d)")
    print(f"  wgrad/dgrad at equal FLOPs: {s['kernel_efficiency']['wgrad_over_dgrad_min']:.2f} .. "
          f"{s['kernel_efficiency']['wgrad_over_dgrad_max']:.2f}")
    if prec_drop:
        print(f"  bf16 lowers w by        : "
              f"{100*s['precision']['relative_w_drop_median']:.0f} % (median of "
              f"{s['precision']['n_pairs']} paired shapes)")


if __name__ == "__main__":
    main()
