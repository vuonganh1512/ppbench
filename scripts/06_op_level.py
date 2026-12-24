#!/usr/bin/env python3
"""Operation-level decomposition of a transformer block into F, B and W.

Why this exists
---------------
The block-level protocol derives T_W by subtraction, T_W = T_BW - T_B. That is
a difference of two noisy measurements, so its relative error blows up exactly
where T_W is small -- which is the regime the feasibility condition cares about.
On a 2-core machine roughly half of the block-level rows fail a cross-trial
agreement check, and the failures concentrate at low w.

This script measures each constituent operation in its own tight loop and sums
them into the three categories, so no subtraction of large numbers is involved.

The decomposition
-----------------
For a weight-bearing linear layer y = x W (x: [N, din], W: [din, dout]):

    forward  y  = x  W          -> F
    dgrad    dx = dy W^T        -> B   (the upstream stage needs it immediately)
    wgrad    dW = x^T dy        -> W   (nothing downstream needs it)

All three have identical FLOP counts, so any difference between them is kernel
efficiency, not arithmetic.

The attention core (scores, softmax, attn@V) carries no weights, so its whole
backward is B. LayerNorm and GELU backward are likewise B, apart from the
negligible LayerNorm affine gradients, which we measure and report separately
rather than assume away.

    T_F = every forward
    T_W = the wgrad GEMMs (+ LayerNorm affine grads)
    T_B = every other backward operation
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- timing
def timed(fn, target_ms=400.0, min_reps=5, max_reps=200, warmup=3):
    """Time `fn` with a repeat count chosen so the loop runs ~target_ms.

    Cheap ops get many repeats (so the timer resolution stops mattering) and
    expensive ops get few (so the sweep finishes). Returns the median of the
    per-repeat times and the spread.
    """
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    fn()
    probe_ms = (time.perf_counter() - t0) * 1e3
    reps = int(max(min_reps, min(max_reps, target_ms / max(probe_ms, 1e-3))))
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    med = statistics.median(samples)
    p10, p90 = samples[int(0.1 * (reps - 1))], samples[int(0.9 * (reps - 1))]
    return {"ms": med, "p10": p10, "p90": p90, "reps": reps,
            "spread": (p90 - p10) / med if med else float("inf")}


def linear_ops(N, din, dout, dtype, target_ms):
    """fwd / dgrad / wgrad for one linear layer, timed separately."""
    x = torch.randn(N, din, dtype=dtype)
    W = torch.randn(din, dout, dtype=dtype)
    dy = torch.randn(N, dout, dtype=dtype)
    Wt = W.t().contiguous()
    xt = x.t().contiguous()
    return {
        "fwd": timed(lambda: torch.mm(x, W), target_ms),
        "dgrad": timed(lambda: torch.mm(dy, Wt), target_ms),
        "wgrad": timed(lambda: torch.mm(xt, dy), target_ms),
        "flops": 2.0 * N * din * dout,
    }


def attention_ops(B, h, S, dh, dtype, target_ms):
    """Attention core forward and backward. No weights, so all backward is B."""
    q = torch.randn(B, h, S, dh, dtype=dtype, requires_grad=True)
    k = torch.randn(B, h, S, dh, dtype=dtype, requires_grad=True)
    v = torch.randn(B, h, S, dh, dtype=dtype, requires_grad=True)
    go = torch.randn(B, h, S, dh, dtype=dtype)

    def fwd():
        with torch.no_grad():
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def fwd_bwd():
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.autograd.grad(o, [q, k, v], go, retain_graph=False)

    f = timed(fwd, target_ms)
    fb = timed(fwd_bwd, target_ms)
    return {"fwd": f, "fwd_bwd": fb,
            "bwd_ms": max(fb["ms"] - f["ms"], 0.0),
            "flops_fwd": 2.0 * 2.0 * B * h * S * S * dh}


def pointwise_ops(N, d, ff, dtype, target_ms):
    """LayerNorm and GELU, forward and backward.

    The LayerNorm affine parameters do carry gradients, so we separate them:
    they belong to W, not B, even though they are tiny.
    """
    x = torch.randn(N, d, dtype=dtype, requires_grad=True)
    g = torch.randn(N, d, dtype=dtype)
    wgt = torch.randn(d, dtype=dtype, requires_grad=True)
    bia = torch.randn(d, dtype=dtype, requires_grad=True)

    def ln_f():
        with torch.no_grad():
            return F.layer_norm(x, (d,), wgt, bia)

    def ln_fb_input():
        y = F.layer_norm(x, (d,), wgt, bia)
        torch.autograd.grad(y, x, g, retain_graph=False)

    def ln_fb_all():
        y = F.layer_norm(x, (d,), wgt, bia)
        torch.autograd.grad(y, [x, wgt, bia], g, retain_graph=False)

    h = torch.randn(N, ff, dtype=dtype, requires_grad=True)
    gh = torch.randn(N, ff, dtype=dtype)

    def gelu_f():
        with torch.no_grad():
            return F.gelu(h, approximate="tanh")

    def gelu_fb():
        y = F.gelu(h, approximate="tanh")
        torch.autograd.grad(y, h, gh, retain_graph=False)

    lnf = timed(ln_f, target_ms)
    lnbi = timed(ln_fb_input, target_ms)
    lnba = timed(ln_fb_all, target_ms)
    gf = timed(gelu_f, target_ms)
    gfb = timed(gelu_fb, target_ms)
    return {
        "ln_fwd_ms": lnf["ms"],
        "ln_bwd_input_ms": max(lnbi["ms"] - lnf["ms"], 0.0),
        "ln_bwd_affine_ms": max(lnba["ms"] - lnbi["ms"], 0.0),
        "gelu_fwd_ms": gf["ms"],
        "gelu_bwd_ms": max(gfb["ms"] - gf["ms"], 0.0),
        "raw": {"ln_f": lnf, "ln_fb_i": lnbi, "ln_fb_a": lnba,
                "gelu_f": gf, "gelu_fb": gfb},
    }


# ------------------------------------------------------------ one block
def measure_block(d, S, B, ff_mult, n_head, dtype_s="fp32", target_ms=400.0):
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_s]
    N = B * S
    ff = ff_mult * d
    dh = d // n_head

    qkv = linear_ops(N, d, 3 * d, dtype, target_ms)
    proj = linear_ops(N, d, d, dtype, target_ms)
    fc1 = linear_ops(N, d, ff, dtype, target_ms)
    fc2 = linear_ops(N, ff, d, dtype, target_ms)
    attn = attention_ops(B, n_head, S, dh, dtype, target_ms)
    pw = pointwise_ops(N, d, ff, dtype, target_ms)

    lins = {"qkv": qkv, "attn_proj": proj, "fc1": fc1, "fc2": fc2}

    T_F = (sum(l["fwd"]["ms"] for l in lins.values())
           + attn["fwd"]["ms"] + 2 * pw["ln_fwd_ms"] + pw["gelu_fwd_ms"])
    T_W = (sum(l["wgrad"]["ms"] for l in lins.values())
           + 2 * pw["ln_bwd_affine_ms"])
    T_B = (sum(l["dgrad"]["ms"] for l in lins.values())
           + attn["bwd_ms"] + 2 * pw["ln_bwd_input_ms"] + pw["gelu_bwd_ms"])

    r = T_B / T_F if T_F else float("nan")
    w = T_W / T_B if T_B else float("nan")
    w_star = (1 + r) / (2 * r) if r else float("nan")

    worst_spread = max(
        [l[k]["spread"] for l in lins.values() for k in ("fwd", "dgrad", "wgrad")]
        + [attn["fwd"]["spread"], attn["fwd_bwd"]["spread"]])

    # A max over every op punishes cheap pointwise kernels whose relative
    # jitter is large but whose absolute contribution is negligible. What
    # matters is how much jitter the CATEGORY TOTAL inherits, so weight each
    # op's spread by the share of the total it contributes.
    def _weighted(pairs):
        tot = sum(ms for ms, _ in pairs)
        return (sum(ms * sp for ms, sp in pairs) / tot) if tot else float("inf")

    spread_F = _weighted([(l["fwd"]["ms"], l["fwd"]["spread"]) for l in lins.values()]
                         + [(attn["fwd"]["ms"], attn["fwd"]["spread"])])
    spread_W = _weighted([(l["wgrad"]["ms"], l["wgrad"]["spread"])
                          for l in lins.values()])
    spread_B = _weighted([(l["dgrad"]["ms"], l["dgrad"]["spread"])
                          for l in lins.values()]
                         + [(attn["bwd_ms"], attn["fwd_bwd"]["spread"])])

    # where does B actually go? this is the explanation for w < 1
    b_parts = {
        "dgrad_ms": sum(l["dgrad"]["ms"] for l in lins.values()),
        "attention_bwd_ms": attn["bwd_ms"],
        "layernorm_bwd_ms": 2 * pw["ln_bwd_input_ms"],
        "gelu_bwd_ms": pw["gelu_bwd_ms"],
    }

    return {
        "d_model": d, "seq_len": S, "micro_batch_size": B, "tokens": N,
        "ff_mult": ff_mult, "n_head": n_head, "head_dim": dh, "dtype": dtype_s,
        "T_F_ms": T_F, "T_B_ms": T_B, "T_W_ms": T_W,
        "r_TB_over_TF": r, "w_TW_over_TB": w, "w_star": w_star,
        "headroom": w / w_star if w_star else float("nan"),
        "zero_bubble_feasible": bool(w >= w_star),
        "worst_op_spread": worst_spread,
        "spread_F": spread_F, "spread_B": spread_B, "spread_W": spread_W,
        "trustworthy": bool(max(spread_F, spread_B, spread_W) <= 0.20 and T_W > 0),
        "B_breakdown_ms": b_parts,
        "B_attention_share": (b_parts["attention_bwd_ms"] / T_B) if T_B else 0.0,
        "gemm_wgrad_ms": sum(l["wgrad"]["ms"] for l in lins.values()),
        "gemm_dgrad_ms": sum(l["dgrad"]["ms"] for l in lins.values()),
        "gemm_fwd_ms": sum(l["fwd"]["ms"] for l in lins.values()),
        # identical FLOPs -> this ratio isolates kernel efficiency
        "wgrad_over_dgrad": (sum(l["wgrad"]["ms"] for l in lins.values())
                             / sum(l["dgrad"]["ms"] for l in lins.values())),
        "attn_fwd_ms": attn["fwd"]["ms"], "attn_bwd_ms": attn["bwd_ms"],
        "pointwise": {k: v for k, v in pw.items() if k != "raw"},
        "per_linear_ms": {n: {"fwd": l["fwd"]["ms"], "dgrad": l["dgrad"]["ms"],
                              "wgrad": l["wgrad"]["ms"], "flops": l["flops"]}
                          for n, l in lins.items()},
        "key": f"op_d{d}_S{S}_B{B}_ff{ff_mult}_h{n_head}_{dtype_s}",
    }


def build_grid(which):
    g = []
    if which in ("all", "main"):
        for d in [256, 512, 768, 1024, 1536, 2048]:
            for S in [128, 256, 512, 1024]:
                B = 2 if S <= 256 else 1
                g.append((d, S, B, 4, max(1, d // 64), "fp32"))
    if which in ("all", "ff"):
        for d in [512, 1024]:
            for ff in [1, 2, 4, 6, 8]:
                g.append((d, S := 512, 1, ff, max(1, d // 64), "fp32"))
    if which in ("all", "heads"):
        for h in [1, 2, 4, 8, 16, 32]:
            g.append((1024, 512, 1, 4, h, "fp32"))
    if which in ("all", "dtype"):
        for d in [512, 1024, 1536]:
            for S in [256, 1024]:
                for dt in ["fp32", "bf16"]:
                    g.append((d, S, 1, 4, max(1, d // 64), dt))
    if which in ("all", "tokens"):
        for B in [1, 2, 4, 8]:
            g.append((768, 256, B, 4, 12, "fp32"))
    seen, out = set(), []
    for t in g:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser("op_level")
    ap.add_argument("--out", default="results_cpu/op_level.jsonl")
    ap.add_argument("--grid", default="all",
                    choices=["all", "main", "ff", "heads", "dtype", "tokens"])
    ap.add_argument("--target-ms", type=float, default=250.0)
    ap.add_argument("--max-seconds", type=float, default=500)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])

    grid = build_grid(a.grid)
    t0 = time.time()
    n = 0
    print(f"[op] grid={a.grid} total={len(grid)} done={len(done)}", flush=True)
    with open(out, "a") as fh:
        for (d, S, B, ff, h, dt) in grid:
            k = f"op_d{d}_S{S}_B{B}_ff{ff}_h{h}_{dt}"
            if k in done:
                continue
            if time.time() - t0 > a.max_seconds:
                print("[op] time budget reached", flush=True)
                break
            try:
                rec = measure_block(d, S, B, ff, h, dt, a.target_ms)
            except Exception as e:
                print(f"  {k}: ERROR {type(e).__name__}: {e}", flush=True)
                continue
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n += 1
            print(f"  {k:<34} T_F={rec['T_F_ms']:7.1f} T_B={rec['T_B_ms']:7.1f} "
                  f"T_W={rec['T_W_ms']:7.1f} r={rec['r_TB_over_TF']:.2f} "
                  f"w={rec['w_TW_over_TB']:.3f} w*={rec['w_star']:.3f} "
                  f"ZB={'Y' if rec['zero_bubble_feasible'] else 'n'} "
                  f"attn%B={100*rec['B_attention_share']:4.1f} "
                  f"wg/dg={rec['wgrad_over_dgrad']:.2f}"
                  f"{'' if rec['trustworthy'] else '  <-- untrusted'}", flush=True)
    print(f"[op] wrote {n} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
