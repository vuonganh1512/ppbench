#!/usr/bin/env python3
"""Self-test. Run this BEFORE spending GPU hours.

Checks everything that does not require NCCL:

  1. model chunking      -- layer partition, per-chunk I/O shapes, parameter counts
  2. stage -> rank map   -- our mapping against PyTorch's own generate_stage_to_rank_mapping
  3. config validation   -- which (schedule, m, v) combinations are legal
  4. per-pass timing     -- T_F / T_B / T_W on CPU (the real measurement path)
  5. closed forms        -- Eq. (1) and Eq. (2) against an independent recomputation
  6. data pipeline       -- token stream shapes and determinism
  7. schedule build      -- construct every schedule under gloo and dump the REAL
                            action list PyTorch will execute (no communication)

What it deliberately does NOT check: schedule.step(). torch.distributed.pipelining
fuses its point-to-point ops with batch_isend_irecv, which gloo cannot honour, so
the execution path is NCCL-only. Prove that part on the GPU with:

    python -m ppbench.runner --spawn --preflight --model S --micro-batch-size 1
"""
from __future__ import annotations

import datetime
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ppbench.config import MODEL_PRESETS, ALL_SCHEDULES, SINGLE_STAGE_SCHEDULES
from ppbench.model import build_chunk, partition_layers, cross_entropy_loss
from ppbench.bench import (stage_to_rank, local_stage_indices, validate,
                           SCHEDULE_CLASSES)
from ppbench.passes import measure_passes, zero_bubble_prediction, predict_schedule
from ppbench.data import get_stream

OK, FAIL = "  [ok] ", "  [FAIL] "
_failures = []


def check(name, cond, extra=""):
    if cond:
        print(OK + name + (f"  {extra}" if extra else ""))
    else:
        print(FAIL + name + (f"  {extra}" if extra else ""))
        _failures.append(name)


# ---------------------------------------------------------------- 1. model
def test_model():
    print("\n1. model chunking")
    cfg = MODEL_PRESETS["S"]
    for ns in (2, 4, 8):
        parts = partition_layers(cfg.n_layer, ns)
        check(f"partition n_layer={cfg.n_layer} over {ns} stages -> {parts}",
              sum(parts) == cfg.n_layer and max(parts) - min(parts) <= 1)

    ns, B, S, D = 4, 2, 32, cfg.d_model
    import dataclasses
    small = dataclasses.replace(cfg, seq_len=S, n_layer=4, vocab_size=128)
    h = torch.zeros(B, S, dtype=torch.long)
    for si in range(ns):
        ch = build_chunk(small, si, ns, seed=1)
        with torch.no_grad():
            out = ch(h)
        want = ((B, S, small.vocab_size) if si == ns - 1 else (B, S, D))
        check(f"chunk {si} output {tuple(out.shape)}", tuple(out.shape) == want,
              f"expected {want}")
        h = out
    n = sum(p.numel() for p in build_chunk(small, 1, ns, seed=1).parameters())
    check("middle chunk has parameters", n > 0, f"{n:,}")


# ------------------------------------------------------- 2. stage -> rank
def test_mapping():
    print("\n2. stage -> rank mapping")
    from torch.distributed.pipelining import schedules as S
    for world in (2, 4):
        for v in (1, 2):
            ns = world * v
            ours = stage_to_rank("Interleaved1F1B", world, ns)
            theirs = S.generate_stage_to_rank_mapping(world, ns, style="loop")
            check(f"loop  p={world} v={v}", ours == theirs, str(ours))
        ns = world * 2
        ours = stage_to_rank("ZBVZeroBubble", world, ns)
        theirs = S.generate_stage_to_rank_mapping(world, ns, style="v")
        check(f"v     p={world} v=2", ours == theirs, str(ours))
    idx = local_stage_indices("ZBVZeroBubble", 0, 2, 4)
    check("ZBV p=2: rank 0 holds first and last stage", idx == [0, 3], str(idx))


# --------------------------------------------------------- 3. validation
def test_validation():
    print("\n3. configuration validation (p=2)")
    cases = [
        ("1F1B", 8, 1, True), ("1F1B", 8, 2, False),
        ("GPipe", 8, 1, True), ("ZBVZeroBubble", 8, 2, True),
        ("ZBVZeroBubble", 8, 4, False), ("Interleaved1F1B", 8, 2, True),
        ("Interleaved1F1B", 5, 2, False),      # 5 % (5//2=2) != 0
        ("1F1B", 1, 1, False),                 # m < p
    ]
    for sch, m, v, want_ok in cases:
        got = validate(sch, 2, m, v)
        check(f"{sch} m={m} v={v} -> {'legal' if want_ok else 'rejected'}",
              (got is None) == want_ok, got or "")


# ------------------------------------------------------ 4. per-pass timing
def test_passes():
    print("\n4. per-pass timing on CPU (the real measurement path)")
    import dataclasses
    cfg = dataclasses.replace(MODEL_PRESETS["S"], seq_len=64, d_model=128,
                              n_head=4, d_ff=512, vocab_size=256, n_layer=2)
    r = measure_passes(cfg, n_blocks=1, micro_batch_size=1, device="cpu",
                       dtype="fp32", repeats=5, warmup=2, measure_direct_w=False)
    check("T_F > 0", r["T_F_ms"] > 0, f"{r['T_F_ms']:.3f} ms")
    check("T_B > 0", r["T_B_ms"] > 0, f"{r['T_B_ms']:.3f} ms")
    check("T_W >= 0", r["T_W_ms"] >= 0, f"{r['T_W_ms']:.3f} ms")
    if r["T_W_clamped"]:
        check("T_W clamping is detected and reported", bool(r["warnings"]),
              "CPU timing is too coarse for a 1-block stage -- expected here")
    else:
        check("T_BW == T_B + T_W",
              abs(r["T_BW_ms"] - (r["T_B_ms"] + r["T_W_ms"])) < 1e-6)
    check("measurement trust flag present", "trustworthy" in r,
          f"trustworthy={r['trustworthy']}")
    check("w = T_W/T_B reported", r["w_TW_over_TB"] == r["w_TW_over_TB"],
          f"w={r['w_TW_over_TB']:.3f}  r={r['r_TB_over_TF']:.3f}")
    check("zero-bubble verdict present", "zero_bubble_feasible" in r,
          f"feasible={r['zero_bubble_feasible']}")
    return r


# ---------------------------------------------------------- 5. closed forms
def test_formulas():
    print("\n5. closed forms")
    # Eq. (2): equal time sits exactly on the boundary
    p = zero_bubble_prediction(1.0, 1.0, 1.0)
    check("Eq.(2) equal-time is exactly on the boundary",
          abs(p["zero_bubble_headroom_ratio"] - 1.0) < 1e-12)
    check("Eq.(1) equal-time idle ratio = 1/3",
          abs(p["pred_idle_ratio_ZBH1_over_1F1B"] - 1 / 3) < 1e-12)
    check("Eq.(2) ZB-H2 idle = 0 at equal time",
          p["pred_idle_ratio_ZBH2_over_1F1B"] == 0.0)
    q = zero_bubble_prediction(1.0, 2.0, 0.66)
    check("Eq.(2) infeasible at r=2, w=0.33", not q["zero_bubble_feasible"],
          f"headroom={q['zero_bubble_headroom_ratio']:.3f}")
    # Eq. (1) must not depend on p or m
    ratios = set()
    for pp in (2, 4, 8, 16):
        for m in (4, 16, 64):
            a = predict_schedule("1F1B", pp, m, 1.0, 2.0, 0.66)
            b = predict_schedule("InterleavedZeroBubble", pp, m, 1.0, 2.0, 0.66, v=1)
            ratios.add(round(b["pred_idle_ms"] / a["pred_idle_ms"], 12))
    check("Eq.(1) idle ratio independent of p and m", len(ratios) == 1,
          f"ratio={ratios.pop():.6f}")
    z = predict_schedule("ZBVZeroBubble", 2, 8, 1.0, 1.0, 1.0, v=2)
    check("ZBV idle = 0 at equal time", z["pred_idle_ms"] == 0.0)


# -------------------------------------------------------------- 6. data
def test_data():
    print("\n6. data pipeline")
    st = get_stream("smoke", seq_len=64, max_tokens=100_000, seed=7)
    x, y = st.batch(4)
    check("batch shape", tuple(x.shape) == (4, 64) and tuple(y.shape) == (4, 64),
          f"{tuple(x.shape)}")
    check("targets are inputs shifted by one", bool((x[:, 1:] == y[:, :-1]).all()))
    check("smoke corpus flagged as not real", st.is_real is False)
    a = get_stream("smoke", 64, 100_000, seed=7).batch(2)[0]
    b = get_stream("smoke", 64, 100_000, seed=7).batch(2)[0]
    check("same seed -> identical batch", bool((a == b).all()))
    lo = cross_entropy_loss(torch.randn(2, 8, 100), torch.randint(0, 100, (2, 8)))
    check("loss is finite", bool(torch.isfinite(lo)), f"{float(lo):.3f}")


# --------------------------------------------- 7. schedule build (gloo, 2 proc)
def _build_worker(rank, world, q):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29733")
    out = {}
    try:
        dist.init_process_group("gloo", rank=rank, world_size=world,
                                timeout=datetime.timedelta(seconds=60))
        from torch.distributed.pipelining import PipelineStage
        from torch.distributed.pipelining import schedules as S
        import torch.nn as nn
        dev = torch.device("cpu")
        d = 16

        class Tiny(nn.Module):
            def __init__(s):
                super().__init__()
                s.lin = nn.Linear(d, d)

            def forward(s, x):
                return torch.relu(s.lin(x))

        for name in ALL_SCHEDULES:
            v = 1 if name in SINGLE_STAGE_SCHEDULES else 2
            ns = world * v
            mine = local_stage_indices(name, rank, world, ns)
            ex = torch.zeros(1, 4, d)
            stages = [PipelineStage(Tiny().to(dev), i, ns, dev,
                                    input_args=(ex,), output_args=(ex,))
                      for i in mine]
            cls = getattr(S, SCHEDULE_CLASSES[name])
            sch = (cls(stages[0], n_microbatches=4, loss_fn=lambda o, t: o.float().mean())
                   if v == 1 else
                   cls(stages, n_microbatches=4, loss_fn=lambda o, t: o.float().mean()))
            order = getattr(sch, "pipeline_order", None)
            acts = ([str(a) for a in order[rank] if a is not None]
                    if order and rank in order else [])
            out[name] = {"stages_on_rank": mine, "n_actions": len(acts),
                         "actions": acts,
                         "has_W_action": any("W" in a for a in acts)}
        dist.destroy_process_group()
    except Exception:
        out["__error__"] = traceback.format_exc()
    if rank == 0:
        q.put(out)


def test_schedule_build():
    print("\n7. schedule construction under gloo (build only, no p2p)")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_build_worker, args=(r, 2, q)) for r in range(2)]
    for p in procs:
        p.start()
    try:
        res = q.get(timeout=180)
    except Exception:
        res = {"__error__": "timed out waiting for build worker"}
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()

    if "__error__" in res:
        check("schedule build", False, res["__error__"].splitlines()[-1])
        return
    for name in ALL_SCHEDULES:
        info = res.get(name)
        single = name in SINGLE_STAGE_SCHEDULES
        check(f"build {name}", info is not None and info["n_actions"] >= 0,
              "" if info is None else
              (f"stages={info['stages_on_rank']} (single-stage: no action IR)"
               if single else
               f"stages={info['stages_on_rank']} actions={info['n_actions']}"))
    for zb in ("InterleavedZeroBubble", "ZBVZeroBubble"):
        info = res.get(zb, {})
        check(f"{zb} really splits backward into I and W",
              bool(info.get("has_W_action")))
    if res.get("ZBVZeroBubble"):
        print("\n  real action list PyTorch will run on rank 0 (ZBVZeroBubble, m=4):")
        print("    " + " ".join(res["ZBVZeroBubble"]["actions"]))
    if res.get("Interleaved1F1B"):
        print("  real action list on rank 0 (Interleaved1F1B, m=4):")
        print("    " + " ".join(res["Interleaved1F1B"]["actions"]))


def main():
    print("=" * 70)
    print("ppbench self-test  (torch %s, CUDA %s)"
          % (torch.__version__, torch.cuda.is_available()))
    print("=" * 70)
    test_model()
    test_mapping()
    test_validation()
    prof = test_passes()
    test_formulas()
    test_data()
    test_schedule_build()

    print("\n" + "=" * 70)
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED:")
        for f in _failures:
            print("   -", f)
        sys.exit(1)
    print("ALL CHECKS PASSED")
    print(f"\nCPU reference profile: T_F={prof['T_F_ms']:.3f} ms  "
          f"T_B={prof['T_B_ms']:.3f} ms  T_W={prof['T_W_ms']:.3f} ms  "
          f"w={prof['w_TW_over_TB']:.3f}")
    print("CPU numbers are for plumbing only. Next, on a GPU node:")
    print("  python scripts/02_profile_passes.py --model M")
    print("  python -m ppbench.runner --spawn --preflight --model S --micro-batch-size 1")
    print("=" * 70)


if __name__ == "__main__":
    main()
