#!/usr/bin/env python3
"""CPU sweep: how does the weight-gradient share w = T_W/T_B vary with the
shape of a transformer block?

This is the measurement campaign for the paper. It needs no GPU and no network.

Protocol
--------
For every configuration we run `--trials` INDEPENDENT trials, each of which
times T_F, T_B and T_BW over `--repeats` iterations after a warm-up. We report
the median across trials, and we trust a configuration only when the trials
agree with one another: the relative spread of the derived T_W across trials
must be below `--max-spread`. Agreement between independent trials is a much
stronger check than the variance inside a single trial, because it also catches
slow drift (thermal, noisy-neighbour) that a single trial cannot see.

The script is resumable: results append to a JSONL keyed by configuration, and
a rerun skips keys already present. `--max-seconds` makes it stop cleanly at a
time budget so it can be driven in chunks.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from ppbench.config import ModelConfig
from ppbench.passes import measure_passes


def key_of(c: dict) -> str:
    return (f"d{c['d_model']}_S{c['seq_len']}_B{c['micro_batch_size']}"
            f"_ff{c['ff_mult']}_h{c['n_head']}_L{c['n_blocks']}"
            f"_{c['dtype']}_ck{int(c['ckpt'])}")


def build_grid(which: str):
    """The grid. Each sub-grid isolates one term of the structural model."""
    g = []

    # A. main: w versus hidden size and sequence length.
    #    The structural model says w = G/(G + 2A + N) with G ~ 12 d^2 per token
    #    and A ~ 2 S d per token, so w should rise with d and fall with S.
    if which in ("all", "main"):
        for d in [256, 384, 512, 768, 1024, 1536, 2048]:
            for S in [128, 256, 512, 1024]:
                B = 2 if S <= 256 else 1
                g.append(dict(d_model=d, seq_len=S, micro_batch_size=B,
                              ff_mult=4, n_head=max(1, d // 64), n_blocks=1,
                              dtype="fp32", ckpt=False, grid="main"))

    # B. feed-forward width: changes G without touching A.
    if which in ("all", "ff"):
        for d in [512, 1024]:
            for ff in [1, 2, 4, 6, 8]:
                g.append(dict(d_model=d, seq_len=256, micro_batch_size=2,
                              ff_mult=ff, n_head=max(1, d // 64), n_blocks=1,
                              dtype="fp32", ckpt=False, grid="ff"))

    # C. head count at fixed d: FLOPs are unchanged, so any effect is a
    #    kernel-efficiency effect rather than an arithmetic one.
    if which in ("all", "heads"):
        for h in [1, 2, 4, 8, 16, 32]:
            g.append(dict(d_model=1024, seq_len=256, micro_batch_size=2,
                          ff_mult=4, n_head=h, n_blocks=1,
                          dtype="fp32", ckpt=False, grid="heads"))

    # D. tokens per microbatch: w should be roughly invariant, since every
    #    term scales with the token count.
    if which in ("all", "tokens"):
        for B in [1, 2, 4, 8]:
            g.append(dict(d_model=768, seq_len=256, micro_batch_size=B,
                          ff_mult=4, n_head=12, n_blocks=1,
                          dtype="fp32", ckpt=False, grid="tokens"))

    # E. precision: bf16 changes the GEMM/non-GEMM balance, so it should move w.
    if which in ("all", "dtype"):
        for d in [512, 1024, 1536]:
            for S in [256, 512]:
                for dt in ["fp32", "bf16"]:
                    g.append(dict(d_model=d, seq_len=S, micro_batch_size=1,
                                  ff_mult=4, n_head=max(1, d // 64), n_blocks=1,
                                  dtype=dt, ckpt=False, grid="dtype"))

    # F. stage depth: w is a per-block property, so stacking blocks should not
    #    change it. A drift here would indicate a measurement artefact.
    if which in ("all", "depth"):
        for L in [1, 2, 4]:
            g.append(dict(d_model=768, seq_len=256, micro_batch_size=1,
                          ff_mult=4, n_head=12, n_blocks=L,
                          dtype="fp32", ckpt=False, grid="depth"))

    # G. activation checkpointing: recomputation inflates the backward, which
    #    lowers w. A second physical knob on the feasibility condition.
    if which in ("all", "ckpt"):
        for d in [512, 1024]:
            for ck in [False, True]:
                g.append(dict(d_model=d, seq_len=256, micro_batch_size=2,
                              ff_mult=4, n_head=max(1, d // 64), n_blocks=2,
                              dtype="fp32", ckpt=ck, grid="ckpt"))

    seen, out = set(), []
    for c in g:
        k = key_of(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def structural_prediction(d, S, ff_mult, n_head):
    """FLOP-proxy terms, per token, dropping the common factor 2.

    G : GEMMs that own weights -- QKV (3d^2), out-proj (d^2), fc1 and fc2
        (2 * ff_mult * d^2). Both dx and dW exist for these, and only dW is W.
    A : the attention core -- scores (S*d) and attn@V (S*d). No weights, so all
        of its backward lands in B.
    """
    G = (4.0 + 2.0 * ff_mult) * d * d
    A = 2.0 * S * d
    return {"G_per_token": G, "A_per_token": A,
            "w_pred_gemm_only": G / (G + 2 * A),
            "A_over_G": A / G}


def measure_config(c, trials, repeats, warmup, max_spread, seed=1234):
    cfg = ModelConfig(
        name=f"d{c['d_model']}", n_layer=max(c["n_blocks"], 1),
        d_model=c["d_model"], n_head=c["n_head"],
        d_ff=c["ff_mult"] * c["d_model"], seq_len=c["seq_len"],
        vocab_size=1024, activation_checkpointing=c["ckpt"])

    tF, tB, tBW = [], [], []
    t0 = time.time()
    for t in range(trials):
        r = measure_passes(cfg, n_blocks=c["n_blocks"],
                           micro_batch_size=c["micro_batch_size"],
                           device="cpu", dtype=c["dtype"],
                           repeats=repeats, warmup=warmup,
                           measure_direct_w=False, seed=seed + t)
        tF.append(r["T_F_ms"])
        tB.append(r["T_B_ms"])
        tBW.append(r["T_BW_ms"])

    T_F, T_B, T_BW = (statistics.median(tF), statistics.median(tB),
                      statistics.median(tBW))
    T_W_raw = T_BW - T_B
    T_W = max(T_W_raw, 0.0)

    # cross-trial agreement on the DERIVED quantity, which is the fragile one
    per_trial_w = [max(bw - b, 0.0) for b, bw in zip(tB, tBW)]
    med = statistics.median(per_trial_w)
    spread = ((max(per_trial_w) - min(per_trial_w)) / med) if med > 0 else float("inf")

    r_ratio = T_B / T_F if T_F else float("nan")
    w_ratio = T_W / T_B if T_B else float("nan")
    w_star = (1 + r_ratio) / (2 * r_ratio) if r_ratio else float("nan")

    rec = dict(c)
    rec.update({
        "T_F_ms": T_F, "T_B_ms": T_B, "T_BW_ms": T_BW,
        "T_W_ms": T_W, "T_W_raw_ms": T_W_raw,
        "T_F_trials": tF, "T_B_trials": tB, "T_BW_trials": tBW,
        "r_TB_over_TF": r_ratio, "w_TW_over_TB": w_ratio,
        "w_star": w_star,
        "headroom": (w_ratio / w_star) if w_star else float("nan"),
        "zero_bubble_feasible": bool(w_ratio >= w_star),
        "cross_trial_spread": spread,
        "trustworthy": bool(T_W_raw > 0 and spread <= max_spread),
        "tokens": c["micro_batch_size"] * c["seq_len"],
        "trials": trials, "repeats": repeats,
        "elapsed_s": time.time() - t0,
        "key": key_of(c),
    })
    rec.update(structural_prediction(c["d_model"], c["seq_len"],
                                     c["ff_mult"], c["n_head"]))
    return rec


def main():
    ap = argparse.ArgumentParser("cpu_sweep")
    ap.add_argument("--out", default="results_cpu/cpu_sweep.jsonl")
    ap.add_argument("--grid", default="all",
                    choices=["all", "main", "ff", "heads", "tokens", "dtype",
                             "depth", "ckpt"])
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-spread", type=float, default=0.25)
    ap.add_argument("--max-seconds", type=float, default=520)
    ap.add_argument("--threads", type=int, default=0,
                    help="0 = leave torch default")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])

    envp = out.parent / "cpu_env.json"
    if not envp.exists():
        envp.write_text(json.dumps({
            "processor": platform.processor() or "x86_64",
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "cpu_count": os.cpu_count(),
            "bf16": bool(getattr(torch.cpu, "_is_avx512_bf16_supported",
                                 lambda: False)()),
            "cpu_model": _cpu_model(),
        }, indent=2))

    grid = build_grid(args.grid)
    todo = [c for c in grid if key_of(c) not in done]
    print(f"[sweep] grid={args.grid}  total={len(grid)}  done={len(done)}  "
          f"todo={len(todo)}", flush=True)

    t_start = time.time()
    n = 0
    with open(out, "a") as fh:
        for c in todo:
            if time.time() - t_start > args.max_seconds:
                print(f"[sweep] time budget reached; {len(todo)-n} left", flush=True)
                break
            rec = measure_config(c, args.trials, args.repeats, args.warmup,
                                 args.max_spread)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n += 1
            flag = "" if rec["trustworthy"] else "  <-- untrusted"
            print(f"  {rec['key']:<42} T_F={rec['T_F_ms']:7.1f} "
                  f"T_B={rec['T_B_ms']:7.1f} T_W={rec['T_W_ms']:7.1f}  "
                  f"r={rec['r_TB_over_TF']:.2f} w={rec['w_TW_over_TB']:.3f} "
                  f"w*={rec['w_star']:.3f} ZB={'Y' if rec['zero_bubble_feasible'] else 'n'}"
                  f"  ({rec['elapsed_s']:.1f}s){flag}", flush=True)

    total = len(done) + n
    print(f"[sweep] wrote {n} rows this run; {total}/{len(grid)} of grid "
          f"'{args.grid}' complete -> {out}", flush=True)


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


if __name__ == "__main__":
    main()
