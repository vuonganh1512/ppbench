#!/usr/bin/env python3
"""Dry-run of the ANALYSIS half of the pipeline, on this machine, with no GPU.

Why this exists: `schedule.step()` is NCCL-only, so the schedule benchmark
cannot run on a CPU box. Everything downstream of it can, and this script
proves it does -- so that when the GPU run finishes you are not debugging
plotting code with the clock running.

It:
  1. measures REAL per-pass timings on the CPU (small config, genuinely measured)
  2. writes a runs_*.jsonl whose timings are placeholders, explicitly tagged
     corpus="smoke" / is_real_data=false so `03_analyze.py` refuses them unless
     --allow-smoke is passed
  3. runs the analysis and the figures over that fixture

Nothing it writes can leak into a published table: every fabricated row carries
is_real_data=false, and the default analyse path drops those rows.
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppbench.config import MODEL_PRESETS
from ppbench.model import partition_layers
from ppbench.passes import measure_passes, predict_schedule

OUT = ROOT / "results_dryrun"
FIG = ROOT / "figures_dryrun"
TAG = "dryrun"


def main():
    OUT.mkdir(exist_ok=True)
    cfg = dataclasses.replace(MODEL_PRESETS["S"], seq_len=64, d_model=128,
                              n_head=4, d_ff=512, vocab_size=256, n_layer=4)

    print("1/3  measuring real per-pass timings on CPU ...")
    profiles = []
    for nb in sorted({b for ns in (2, 4) for b in partition_layers(cfg.n_layer, ns)}):
        for mb in (1, 2):
            r = measure_passes(cfg, n_blocks=nb, micro_batch_size=mb,
                               device="cpu", dtype="fp32", repeats=15, warmup=5,
                               measure_direct_w=False)
            # CPU timings for a toy model are too coarse to trust; the analysis
            # needs a non-degenerate T_W, so floor it and say so loudly.
            if r["T_W_ms"] <= 0:
                r["T_W_ms"] = 0.15 * r["T_B_ms"]
                r["w_TW_over_TB"] = r["T_W_ms"] / r["T_B_ms"]
                r["warnings"].append("DRY RUN: T_W floored to 0.15*T_B")
            r["trustworthy"] = True          # fixture only
            r["model"] = "DRYRUN"
            profiles.append(r)
            print(f"     blocks={nb} mb={mb}  T_F={r['T_F_ms']:.3f} "
                  f"T_B={r['T_B_ms']:.3f} T_W={r['T_W_ms']:.3f}")
    (OUT / f"passes_{TAG}.json").write_text(json.dumps(profiles, indent=2))

    print("2/3  writing a tagged non-real runs fixture ...")
    p_world, mb, dtype = 2, 1, "fp32"
    rows = []
    for m in (4, 8, 16):
        for sch, v in [("GPipe", 1), ("1F1B", 1), ("LoopedBFS", 2),
                       ("Interleaved1F1B", 2), ("InterleavedZeroBubble", 2),
                       ("ZBVZeroBubble", 2)]:
            ns = p_world * v
            lps = partition_layers(cfg.n_layer, ns)
            nb = max(set(lps), key=lps.count)
            prof = next(p for p in profiles
                        if p["n_blocks_in_stage"] == nb and p["micro_batch_size"] == mb)
            pred = predict_schedule(sch, p_world, m, prof["T_F_ms"],
                                    prof["T_B_ms"], prof["T_W_ms"], v=v,
                                    T_comm=0.05)
            rows.append({
                "schedule": sch, "n_microbatches": m, "v": v,
                "micro_batch_size": mb, "global_batch_size": mb * m,
                "p_world": p_world, "num_stages": ns, "layers_per_stage": lps,
                "dtype": dtype, "model": "DRYRUN", "n_layer": cfg.n_layer,
                "d_model": cfg.d_model, "seq_len": cfg.seq_len,
                "corpus": "smoke", "is_real_data": False,
                "device_name": "FIXTURE-NOT-A-GPU",
                # placeholder wall clock: the closed form plus 7% overhead
                "step_ms_median": pred["pred_makespan_ms"] * 1.07,
                "pipe_ms_median": pred["pred_makespan_ms"] * 1.02,
                "peak_mem_bytes_max": int((1.5 + 0.3 * v) * 2**30),
                "tokens_per_s": (mb * m * cfg.seq_len) /
                                (pred["pred_makespan_ms"] * 1.07 / 1e3),
                "loss_mean": 5.4, "measure_steps": 0, "warmup_steps": 0,
                "activation_checkpointing": False,
                "T_comm_measured_ms": 0.05, "tag": TAG,
            })
    with open(OUT / f"runs_{TAG}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print("3/3  running the analysis over the fixture ...")
    cmd = [sys.executable, str(ROOT / "scripts" / "03_analyze.py"),
           "--results", str(OUT), "--figures", str(FIG), "--allow-smoke"]
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(f"analysis failed with exit code {rc}")

    figs = sorted(FIG.glob("*.png"))
    print(f"\nfigures produced: {len(figs)}")
    for p in figs:
        print("   ", p.relative_to(ROOT), f"{p.stat().st_size//1024} KiB")

    # the default (no --allow-smoke) path must reject this fixture entirely
    rc2 = subprocess.call([sys.executable, str(ROOT / "scripts" / "03_analyze.py"),
                           "--results", str(OUT), "--figures", str(FIG),
                           "--no-plots"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("\nguard check: analysis without --allow-smoke exits nonzero on a "
          f"fixture-only results dir -> {'PASS' if rc2 != 0 else 'FAIL'}")
    if rc2 == 0:
        sys.exit("guard failed: fabricated rows were accepted as real")
    print("\nDRY RUN COMPLETE. Downstream analysis and plotting work.")
    print("Delete results_dryrun/ and figures_dryrun/ before the real run.")


if __name__ == "__main__":
    main()
