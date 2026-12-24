"""Measured per-pass timings: T_F, T_B, T_W.

This is the measurement the whole study turns on. The Zero-Bubble family works
by splitting the backward pass into

    B : the input-gradient pass   (dx) -- has a downstream dependency
    W : the weight-gradient pass  (dW) -- has NO downstream dependency

and using W to fill idle slots. How much filler exists is set by T_W / T_B,
which is a property of the model and the kernels, not of the schedule.

How each quantity is obtained
-----------------------------
T_F   forward only.
T_B   ``autograd.grad(out, inputs=x)``. Because no parameter is listed as an
      input, autograd never schedules the AccumulateGrad nodes, so the dW
      matmuls are genuinely skipped. This is a faithful input-gradient pass.
T_BW  ``autograd.grad(out, inputs=[x, *params])`` -- the ordinary full backward.
T_W   *derived* as T_BW - T_B.

T_W is derived rather than measured directly because a direct
``autograd.grad(out, inputs=params)`` still has to propagate dx through every
layer to reach the earlier weights, so it double-counts the B work. We report
that direct figure as ``T_W_direct_overestimate`` for transparency, but the
paper uses the derived value, which is the same decomposition the Zero-Bubble
cost model assumes.

All timings use CUDA events on GPU and perf_counter on CPU, after a warm-up,
and are reported as a median over repeats together with the interquartile
range so that run-to-run variance is visible rather than hidden.
"""
from __future__ import annotations

import gc
import platform
import statistics
import time
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional

import torch

from .config import ModelConfig
from .model import build_middle_chunk


@dataclass
class TimingStat:
    median_ms: float
    mean_ms: float
    std_ms: float
    p10_ms: float
    p90_ms: float
    n: int

    @staticmethod
    def from_samples(samples: List[float]) -> "TimingStat":
        s = sorted(samples)
        n = len(s)
        return TimingStat(
            median_ms=statistics.median(s),
            mean_ms=statistics.fmean(s),
            std_ms=statistics.pstdev(s) if n > 1 else 0.0,
            p10_ms=s[max(0, int(0.10 * (n - 1)))],
            p90_ms=s[min(n - 1, int(0.90 * (n - 1)))],
            n=n,
        )


def _time_gpu(fn: Callable[[], None], repeats: int, warmup: int) -> List[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        out.append(start.elapsed_time(end))
    return out


def _time_cpu(fn: Callable[[], None], repeats: int, warmup: int) -> List[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def time_it(fn, repeats: int, warmup: int, device: str) -> TimingStat:
    samples = (_time_gpu(fn, repeats, warmup) if device.startswith("cuda")
               else _time_cpu(fn, repeats, warmup))
    return TimingStat.from_samples(samples)


def measure_passes(cfg: ModelConfig,
                   n_blocks: int,
                   micro_batch_size: int,
                   device: str = "cuda",
                   dtype: str = "fp16",
                   repeats: int = 30,
                   warmup: int = 10,
                   measure_direct_w: bool = True,
                   seed: int = 1234) -> Dict:
    """Measure T_F / T_B / T_BW (and derive T_W) for a stage of `n_blocks` blocks.

    The chunk carries neither the embedding nor the LM head, so the numbers
    describe a *middle* pipeline stage -- the shape that dominates a deep
    pipeline and the one the analytic model assumes is uniform.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}[dtype]
    use_amp = (dtype != "fp32") and device.startswith("cuda")

    chunk = build_middle_chunk(cfg, n_blocks=max(n_blocks, 1), seed=seed).to(dev)
    chunk.train()
    assert len(chunk.blocks) == max(n_blocks, 1), (
        f"profiler built {len(chunk.blocks)} blocks, expected {n_blocks}")
    params = [p for p in chunk.parameters() if p.requires_grad]

    B, S, D = micro_batch_size, cfg.seq_len, cfg.d_model
    x = torch.randn(B, S, D, device=dev, requires_grad=True)
    grad_out = torch.randn(B, S, D, device=dev)

    def fwd():
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            return chunk(x)

    # ---- T_F -------------------------------------------------------------
    t_f = time_it(lambda: fwd(), repeats, warmup, device)

    # ---- T_B : input gradients only --------------------------------------
    def bwd_input():
        out = fwd()
        torch.autograd.grad(out, x, grad_out, retain_graph=False)

    t_fb = time_it(bwd_input, repeats, warmup, device)

    # ---- T_BW : full backward (inputs + weights) -------------------------
    def bwd_full():
        out = fwd()
        torch.autograd.grad(out, [x, *params], grad_out, retain_graph=False)

    t_fbw = time_it(bwd_full, repeats, warmup, device)

    direct = None
    if measure_direct_w:
        def bwd_weight_only():
            out = fwd()
            torch.autograd.grad(out, params, grad_out, retain_graph=False)
        direct = time_it(bwd_weight_only, repeats, warmup, device)

    # The forward is inside each backward closure, so subtract it out.
    T_F = t_f.median_ms
    T_B = max(t_fb.median_ms - T_F, 1e-9)
    T_BW = max(t_fbw.median_ms - T_F, 1e-9)
    T_W_raw = T_BW - T_B
    T_W = max(T_W_raw, 0.0)

    # A negative T_W is physically impossible: it means the timing noise is
    # larger than the weight-gradient pass itself. Surface it instead of
    # quietly clamping, because every downstream number depends on T_W.
    clamped = T_W_raw < 0.0
    def _spread(st):
        return (st.p90_ms - st.p10_ms) / st.median_ms if st.median_ms else float("inf")
    noisy = max(_spread(t_f), _spread(t_fb), _spread(t_fbw)) > 0.20
    warnings = []
    if clamped:
        warnings.append(
            f"T_BW ({T_BW:.4f} ms) < T_B ({T_B:.4f} ms): T_W clamped to 0. "
            "Timing noise exceeds the weight-gradient pass -- increase "
            "micro_batch_size, n_blocks or repeats.")
    if noisy:
        warnings.append(
            "p90/p10 spread exceeds 20% of the median; timings are unstable.")

    peak_mem = (torch.cuda.max_memory_allocated(dev) if device.startswith("cuda")
                else None)

    res = {
        "model": cfg.name,
        "n_layer_total": cfg.n_layer,
        "n_blocks_in_stage": n_blocks,
        "d_model": cfg.d_model,
        "n_head": cfg.n_head,
        "seq_len": cfg.seq_len,
        "micro_batch_size": micro_batch_size,
        "dtype": dtype,
        "device_name": (torch.cuda.get_device_name(dev)
                        if device.startswith("cuda") else platform.processor() or "cpu"),
        "activation_checkpointing": cfg.activation_checkpointing,
        "T_F_ms": T_F,
        "T_B_ms": T_B,
        "T_W_ms": T_W,
        "T_BW_ms": T_BW,
        "T_W_raw_ms": T_W_raw,
        "T_W_clamped": clamped,
        "timing_noisy": noisy,
        "warnings": warnings,
        "trustworthy": (not clamped) and (not noisy),
        "r_TB_over_TF": T_B / T_F if T_F else float("nan"),
        "w_TW_over_TB": T_W / T_B if T_B else float("nan"),
        "TW_over_TF": T_W / T_F if T_F else float("nan"),
        "raw_fwd": asdict(t_f),
        "raw_fwd_plus_B": asdict(t_fb),
        "raw_fwd_plus_BW": asdict(t_fbw),
        "T_W_direct_overestimate_ms": (direct.median_ms - T_F) if direct else None,
        "peak_mem_bytes": peak_mem,
        "repeats": repeats,
        "warmup": warmup,
    }
    res.update(zero_bubble_prediction(T_F, T_B, T_W))

    del chunk, x, grad_out, params
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    return res


def zero_bubble_prediction(T_F: float, T_B: float, T_W: float) -> Dict:
    """Apply the paper's closed forms to a *measured* timing profile.

    Eq. (1)  I(ZB-H1)/I(1F1B) = (T_F + T_B - T_W) / (T_F + T_B + T_W)
    Eq. (2)  zero bubble is attainable iff T_W >= (T_F + T_B) / 2
    """
    denom = T_F + T_B + T_W
    ratio_h1 = (T_F + T_B - T_W) / denom if denom else float("nan")
    ratio_h2 = max((T_F + T_B - 2 * T_W), 0.0) / denom if denom else float("nan")
    w_star = (T_F + T_B) / 2.0
    return {
        "pred_idle_ratio_ZBH1_over_1F1B": ratio_h1,
        "pred_idle_ratio_ZBH2_over_1F1B": ratio_h2,
        "zero_bubble_threshold_TW_ms": w_star,
        "zero_bubble_feasible": bool(T_W >= w_star),
        "zero_bubble_headroom_ratio": (T_W / w_star) if w_star else float("nan"),
    }


def predict_schedule(schedule: str, p: int, m: int,
                     T_F: float, T_B: float, T_W: float,
                     v: int = 1, T_comm: float = 0.0) -> Dict:
    """Predicted makespan / bubble fraction for one configuration.

    Uses the same closed forms as the analytic part of the paper, but every
    input is a measured quantity.
    """
    U = m * (T_F + T_B + T_W)
    C = T_F + T_B + T_W
    if schedule in ("GPipe", "1F1B"):
        idle = (p - 1) * C
        vv = 1
    elif schedule in ("Interleaved1F1B", "LoopedBFS"):
        idle = (p - 1) * C / v
        vv = v
    elif schedule == "InterleavedZeroBubble":
        idle = (p - 1) * (T_F + T_B - T_W) / v
        vv = v
    elif schedule == "ZBVZeroBubble":
        idle = max((p - 1) * (T_F + T_B - 2 * T_W), 0.0)
        vv = v
    else:
        raise ValueError(schedule)
    idle = max(idle, 0.0) + 2 * (p - 1) * T_comm * vv
    makespan = U + idle
    return {
        "pred_makespan_ms": makespan,
        "pred_bubble_fraction": idle / makespan if makespan else float("nan"),
        "pred_idle_ms": idle,
        "pred_useful_ms": U,
    }
