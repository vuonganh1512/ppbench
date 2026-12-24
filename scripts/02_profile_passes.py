#!/usr/bin/env python3
"""Pass 1: measure T_F, T_B, T_W on ONE GPU.

This needs a single device, so it runs on Kaggle, Colab, or any workstation.
It is the measurement the paper's central claim rests on: the Zero-Bubble
advantage is governed by T_W / T_B, and zero bubble is attainable only when
T_W >= (T_F + T_B) / 2.

Output: results/passes_<tag>.json  +  results/passes_<tag>.csv
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ppbench.config import MODEL_PRESETS
from ppbench.model import partition_layers
from ppbench.passes import measure_passes


def main():
    ap = argparse.ArgumentParser("profile_passes")
    ap.add_argument("--models", default="S,M",
                    help="comma list of presets: " + ",".join(MODEL_PRESETS))
    ap.add_argument("--micro-batch-sizes", default="1,2,4")
    ap.add_argument("--num-stages", default="2,4",
                    help="stage counts whose per-stage block counts to profile")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--activation-checkpointing", action="store_true")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA not available. Use --device cpu for a plumbing check only.")
    if args.dtype == "bf16" and args.device == "cuda" and not torch.cuda.is_bf16_supported():
        sys.exit("bf16 is not supported on this GPU (expected on T4). Use --dtype fp16.")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or time.strftime("%Y%m%d-%H%M%S")

    models = [m.strip() for m in args.models.split(",")]
    mbs = [int(x) for x in args.micro_batch_sizes.split(",")]
    stage_counts = [int(x) for x in args.num_stages.split(",")]

    rows = []
    for mname in models:
        cfg = MODEL_PRESETS[mname]
        over = {}
        if args.seq_len:
            over["seq_len"] = args.seq_len
        if args.activation_checkpointing:
            over["activation_checkpointing"] = True
        if over:
            cfg = dataclasses.replace(cfg, **over)

        blocks = sorted({b for ns in stage_counts
                         for b in partition_layers(cfg.n_layer, ns)})
        for nb in blocks:
            for b in mbs:
                try:
                    r = measure_passes(cfg, n_blocks=nb, micro_batch_size=b,
                                       device=args.device, dtype=args.dtype,
                                       repeats=args.repeats, warmup=args.warmup)
                except torch.cuda.OutOfMemoryError:
                    print(f"[oom]  {mname} blocks={nb} mb={b}", flush=True)
                    torch.cuda.empty_cache()
                    continue
                rows.append(r)
                flag = "" if r["trustworthy"] else "  <-- LOW CONFIDENCE"
                print(f"[ok]   {mname:<5} blocks={nb:<2} mb={b}  "
                      f"T_F={r['T_F_ms']:7.2f}  T_B={r['T_B_ms']:7.2f}  "
                      f"T_W={r['T_W_ms']:7.2f}  r={r['r_TB_over_TF']:.2f}  "
                      f"w={r['w_TW_over_TB']:.3f}  "
                      f"zero_bubble={r['zero_bubble_feasible']}{flag}",
                      flush=True)
                for w in r["warnings"]:
                    print("       ! " + w, flush=True)

    jpath = outdir / f"passes_{tag}.json"
    jpath.write_text(json.dumps(rows, indent=2))

    if rows:
        cols = [k for k, v in rows[0].items() if not isinstance(v, (dict, list))]
        cpath = outdir / f"passes_{tag}.csv"
        with open(cpath, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        print(f"\n[done] {len(rows)} rows -> {jpath} and {cpath}")

        good = [r for r in rows if r["trustworthy"]]
        if good:
            ws = sorted(r["w_TW_over_TB"] for r in good)
            rs = sorted(r["r_TB_over_TF"] for r in good)
            feas = sum(r["zero_bubble_feasible"] for r in good)
            print("\n--- headline ---")
            print(f"  measured T_W/T_B  : {ws[0]:.3f} .. {ws[-1]:.3f} "
                  f"(median {ws[len(ws)//2]:.3f})")
            print(f"  measured T_B/T_F  : {rs[0]:.3f} .. {rs[-1]:.3f} "
                  f"(median {rs[len(rs)//2]:.3f})")
            print(f"  zero bubble attainable in {feas} / {len(good)} configurations "
                  f"(needs T_W >= (T_F+T_B)/2)")
        else:
            print("\nNo trustworthy rows: raise --repeats, --micro-batch-sizes, "
                  "or profile more blocks per stage.")
    else:
        print("no rows produced")


if __name__ == "__main__":
    main()
