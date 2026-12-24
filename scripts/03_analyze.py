#!/usr/bin/env python3
"""Pass 3: join the measurements, derive the bubble, and compare against the
closed-form predictions.

Inputs
------
results/passes_*.json   per-pass timings  (scripts/02_profile_passes.py)
results/runs_*.jsonl    schedule wall-clock (ppbench.runner)

Outputs
-------
results/results.csv     one row per measured configuration
results/summary.md      the numbers to quote in the paper
figures/*.png           figures, all from measured data

Measured bubble fraction
------------------------
    bubble = 1 - m * (T_F + T_B + T_W)_stage / step_ms

i.e. the Qi et al. (ICLR 2024) definition, with the "useful compute" term taken
from the measured per-pass profile of a stage of the same shape rather than
assumed. Rows whose matching profile is missing or untrustworthy get a null
bubble instead of a guess.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppbench.passes import predict_schedule


def load_passes(resdir: Path):
    rows = []
    for p in sorted(resdir.glob("passes_*.json")):
        rows.extend(json.loads(p.read_text()))
    return rows


def load_runs(resdir: Path):
    rows = []
    for p in sorted(resdir.glob("runs_*.jsonl")):
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def match_profile(profiles, run):
    """Find the per-pass profile for the stage shape this run actually used."""
    lps = run.get("layers_per_stage") or []
    if not lps:
        return None
    nb = max(set(lps), key=lps.count)          # the modal stage depth
    best = None
    for p in profiles:
        if (p["d_model"] == run["d_model"] and p["seq_len"] == run["seq_len"]
                and p["n_blocks_in_stage"] == nb
                and p["micro_batch_size"] == run["micro_batch_size"]
                and p["dtype"] == run["dtype"]):
            if best is None or (p["trustworthy"] and not best["trustworthy"]):
                best = p
    return best


def main():
    ap = argparse.ArgumentParser("analyze")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--allow-smoke", action="store_true",
                    help="include synthetic-corpus rows (never for the paper)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    resdir, figdir = Path(args.results), Path(args.figures)
    figdir.mkdir(parents=True, exist_ok=True)

    profiles = load_passes(resdir)
    runs = load_runs(resdir)
    if not runs:
        sys.exit(f"no runs_*.jsonl in {resdir}/ -- run ppbench.runner first")
    print(f"[load] {len(profiles)} pass profiles, {len(runs)} run rows")

    live = [r for r in runs if "skipped" not in r]
    dropped_smoke = 0
    if not args.allow_smoke:
        before = len(live)
        live = [r for r in live if r.get("is_real_data", False)]
        dropped_smoke = before - len(live)
        if dropped_smoke:
            print(f"[filter] dropped {dropped_smoke} synthetic-corpus rows "
                  "(pass --allow-smoke to keep them)")
    if not live:
        sys.exit("no rows measured on real data")

    base = {}          # (model, m, mb, dtype) -> 1F1B step_ms, for relative speed
    for r in live:
        if r["schedule"] == "1F1B":
            base[(r["model"], r["n_microbatches"], r["micro_batch_size"],
                  r["dtype"])] = r["step_ms_median"]

    out = []
    for r in live:
        prof = match_profile(profiles, r)
        row = dict(r)
        p = r["p_world"]
        m = r["n_microbatches"]
        v = r["v"]

        if prof:
            TF, TB, TW = prof["T_F_ms"], prof["T_B_ms"], prof["T_W_ms"]
            useful = m * (TF + TB + TW)
            step = r["step_ms_median"]
            row.update({
                "T_F_ms": TF, "T_B_ms": TB, "T_W_ms": TW,
                "r_TB_over_TF": prof["r_TB_over_TF"],
                "w_TW_over_TB": prof["w_TW_over_TB"],
                "profile_trustworthy": prof["trustworthy"],
                "useful_compute_ms": useful,
                "measured_bubble_fraction": (1.0 - useful / step) if step else None,
                "zero_bubble_feasible": prof["zero_bubble_feasible"],
                "zero_bubble_headroom_ratio": prof["zero_bubble_headroom_ratio"],
            })
            pred = predict_schedule(r["schedule"], p, m, TF, TB, TW, v=v,
                                    T_comm=r.get("T_comm_measured_ms", 0.0) or 0.0)
            row.update(pred)
            if pred["pred_makespan_ms"]:
                row["pred_vs_measured_rel_err"] = (
                    (pred["pred_makespan_ms"] - step) / step)
        else:
            row["profile_missing"] = True

        b = base.get((r["model"], m, r["micro_batch_size"], r["dtype"]))
        row["rel_throughput_vs_1F1B"] = (b / r["step_ms_median"]) if b else None
        out.append(row)

    cols, seen = [], set()
    for r in out:
        for k in r:
            if k not in seen and not isinstance(r[k], (list, dict)):
                seen.add(k)
                cols.append(k)
    cpath = resdir / "results.csv"
    with open(cpath, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(out)
    print(f"[write] {len(out)} rows -> {cpath}")

    write_summary(out, profiles, resdir / "summary.md")
    if not args.no_plots:
        try:
            from ppbench.plots import make_all
            made = make_all(out, profiles, figdir)
            print(f"[write] {len(made)} figures -> {figdir}/")
        except Exception as e:
            print(f"[warn] plotting failed: {type(e).__name__}: {e}")


def write_summary(rows, profiles, path: Path):
    good = [p for p in profiles if p.get("trustworthy")]
    L = ["# ppbench measured summary", ""]

    if good:
        L += ["## Measured per-pass timings", "",
              "| model | blocks/stage | mb | T_F (ms) | T_B (ms) | T_W (ms) "
              "| r=T_B/T_F | w=T_W/T_B | zero bubble? |",
              "|---|---|---|---|---|---|---|---|---|"]
        for p in good:
            L.append(f"| {p['model']} | {p['n_blocks_in_stage']} | "
                     f"{p['micro_batch_size']} | {p['T_F_ms']:.2f} | "
                     f"{p['T_B_ms']:.2f} | {p['T_W_ms']:.2f} | "
                     f"{p['r_TB_over_TF']:.2f} | {p['w_TW_over_TB']:.3f} | "
                     f"{'YES' if p['zero_bubble_feasible'] else 'no'} |")
        ws = sorted(p["w_TW_over_TB"] for p in good)
        feas = sum(p["zero_bubble_feasible"] for p in good)
        L += ["", f"Measured `T_W/T_B` spans {ws[0]:.3f}-{ws[-1]:.3f} "
                  f"(median {ws[len(ws)//2]:.3f}). The zero-bubble condition "
                  f"`T_W >= (T_F+T_B)/2` holds in {feas} of {len(good)} "
                  "measured configurations.", ""]

    L += ["## Measured schedule throughput", "",
          "| schedule | m | v | step (ms) | tok/s | rel. vs 1F1B | peak mem (GiB) "
          "| measured bubble | predicted bubble |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["n_microbatches"], r["schedule"])):
        def f(k, fmt="{:.3f}"):
            v = r.get(k)
            return fmt.format(v) if isinstance(v, (int, float)) and not (
                isinstance(v, float) and math.isnan(v)) else "-"
        L.append(f"| {r['schedule']} | {r['n_microbatches']} | {r['v']} | "
                 f"{f('step_ms_median','{:.1f}')} | "
                 f"{f('tokens_per_s','{:.0f}')} | {f('rel_throughput_vs_1F1B')} | "
                 f"{(r.get('peak_mem_bytes_max') or 0)/2**30:.2f} | "
                 f"{f('measured_bubble_fraction')} | {f('pred_bubble_fraction')} |")

    errs = [abs(r["pred_vs_measured_rel_err"]) for r in rows
            if isinstance(r.get("pred_vs_measured_rel_err"), float)]
    if errs:
        errs.sort()
        L += ["", "## Prediction accuracy", "",
              f"- configurations compared: {len(errs)}",
              f"- median absolute relative error: {errs[len(errs)//2]*100:.1f} %",
              f"- worst: {errs[-1]*100:.1f} %", ""]

    path.write_text("\n".join(L))
    print(f"[write] {path}")


if __name__ == "__main__":
    main()
