"""Run the real PyTorch pipeline schedules on real GPUs and measure them.

This module is launched once per rank (torchrun, or mp.spawn from a notebook).
For every (schedule, m, v) it performs real training steps on real WikiText-103
batches and records:

  * step_ms          -- wall clock of one optimiser step, max over ranks
  * pipe_ms          -- wall clock of the schedule.step() call alone
  * peak_mem_bytes   -- torch.cuda.max_memory_allocated on this rank
  * tokens_per_s     -- global batch tokens / step_ms
  * loss             -- so the reader can see the run actually trained

Nothing here is modelled. The only derived quantity is the bubble fraction,
and it is computed from two measurements:

    bubble = 1 - (m * (T_F + T_B + T_W)_stage) / step_ms

where the numerator comes from `passes.measure_passes` run on a stage of the
same shape. That is the definition of Qi et al. (ICLR 2024) with a measured
"useful compute" term instead of an assumed one.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

from torch.distributed.pipelining import PipelineStage
from torch.distributed.pipelining import schedules as SCHED

from .config import ModelConfig, RunConfig, SINGLE_STAGE_SCHEDULES
from .model import build_chunk, cross_entropy_loss, partition_layers
from .data import get_stream

SCHEDULE_CLASSES = {
    "GPipe": "ScheduleGPipe",
    "1F1B": "Schedule1F1B",
    "Interleaved1F1B": "ScheduleInterleaved1F1B",
    "LoopedBFS": "ScheduleLoopedBFS",
    "InterleavedZeroBubble": "ScheduleInterleavedZeroBubble",
    "ZBVZeroBubble": "ScheduleZBVZeroBubble",
}


# --------------------------------------------------------------------------
# stage <-> rank mapping
# --------------------------------------------------------------------------
def stage_style(schedule: str) -> str:
    return "v" if schedule == "ZBVZeroBubble" else "loop"


def stage_to_rank(schedule: str, world: int, num_stages: int) -> Dict[int, int]:
    if stage_style(schedule) == "v":
        return SCHED.generate_stage_to_rank_mapping(world, num_stages, style="v")
    return {i: i % world for i in range(num_stages)}


def local_stage_indices(schedule: str, rank: int, world: int,
                        num_stages: int) -> List[int]:
    mapping = stage_to_rank(schedule, world, num_stages)
    return sorted(i for i, r in mapping.items() if r == rank)


def validate(schedule: str, world: int, m: int, v: int) -> Optional[str]:
    """Return a reason string if this configuration is not runnable, else None."""
    if schedule in SINGLE_STAGE_SCHEDULES and v != 1:
        return f"{schedule} is a single-stage schedule; needs v=1"
    if schedule == "ZBVZeroBubble" and v != 2:
        return "ZBVZeroBubble requires exactly 2 stages per rank (v=2)"
    if schedule not in SINGLE_STAGE_SCHEDULES and v < 2:
        return f"{schedule} needs v>=2"
    if m < world:
        return f"n_microbatches ({m}) must be >= pipeline size ({world})"
    if schedule in ("Interleaved1F1B", "InterleavedZeroBubble"):
        rounds = max(1, m // world)
        if m % rounds != 0:
            return (f"{schedule}: n_microbatches {m} not divisible by "
                    f"num_rounds {rounds}")
    return None


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------
def _dry_forward(module: nn.Module, example_in: torch.Tensor,
                 amp_dtype, use_amp: bool) -> torch.Tensor:
    """Run one forward to discover the real output shape/dtype.

    Guessing the output dtype under autocast is fragile; measuring it is not.
    """
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            out = module(example_in)
    return out.detach()


def build_stages(cfg: ModelConfig, rc: RunConfig, rank: int, world: int,
                 device: torch.device) -> Tuple[List[PipelineStage], List[nn.Module], int]:
    num_stages = world * rc.stages_per_rank
    my_stages = local_stage_indices(rc.schedule, rank, world, num_stages)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}[rc.dtype]
    use_amp = (rc.dtype != "fp32") and device.type == "cuda"

    stages, mods = [], []
    B, S, D = rc.micro_batch_size, cfg.seq_len, cfg.d_model
    for si in my_stages:
        mod = build_chunk(cfg, si, num_stages, seed=rc.seed).to(device)
        if si == 0:
            ex_in = torch.zeros(B, S, dtype=torch.long, device=device)
        else:
            ex_in = torch.zeros(B, S, D, device=device)
        ex_out = _dry_forward(mod, ex_in, amp_dtype, use_amp)
        stage = PipelineStage(
            mod, stage_index=si, num_stages=num_stages, device=device,
            input_args=(ex_in,), output_args=(ex_out,),
        )
        stages.append(stage)
        mods.append(mod)
        del ex_in, ex_out
    return stages, mods, num_stages


def build_schedule(rc: RunConfig, stages: List[PipelineStage]):
    cls = getattr(SCHED, SCHEDULE_CLASSES[rc.schedule])
    if rc.schedule in SINGLE_STAGE_SCHEDULES:
        return cls(stages[0], n_microbatches=rc.n_microbatches,
                   loss_fn=cross_entropy_loss)
    return cls(stages, n_microbatches=rc.n_microbatches,
               loss_fn=cross_entropy_loss)


# --------------------------------------------------------------------------
# measure
# --------------------------------------------------------------------------
def run_one(cfg: ModelConfig, rc: RunConfig, rank: int, world: int,
            stream=None) -> Dict:
    """Measure a single (schedule, m, v) configuration on this rank."""
    reason = validate(rc.schedule, world, rc.n_microbatches, rc.stages_per_rank)
    if reason:
        return {"skipped": reason, "schedule": rc.schedule,
                "n_microbatches": rc.n_microbatches, "v": rc.stages_per_rank}

    device = (torch.device(f"cuda:{rank % max(torch.cuda.device_count(), 1)}")
              if rc.device == "cuda" else torch.device("cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(rc.seed)
    stages, mods, num_stages = build_stages(cfg, rc, rank, world, device)
    sched = build_schedule(rc, stages)

    params = [p for m in mods for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.0)

    mapping = stage_to_rank(rc.schedule, world, num_stages)
    first_rank = mapping[0]
    last_rank = mapping[num_stages - 1]
    global_bs = rc.micro_batch_size * rc.n_microbatches

    if stream is None:
        stream = get_stream(rc.data, cfg.seq_len, rc.max_tokens_cache, rc.seed)

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}[rc.dtype]
    use_amp = (rc.dtype != "fp32") and device.type == "cuda"

    def one_step() -> Tuple[float, Optional[float]]:
        x, y = stream.batch(global_bs, device="cpu")
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        losses: List[torch.Tensor] = []
        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            kw = {}
            if rank == last_rank:
                kw = {"target": y, "losses": losses}
            if rank == first_rank:
                sched.step(x, **kw)
            else:
                sched.step(**kw)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pipe_ms = (time.perf_counter() - t0) * 1e3
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        loss = (float(torch.stack(losses).mean().item()) if losses else None)
        return pipe_ms, loss

    # --- warm-up ---------------------------------------------------------
    for _ in range(rc.warmup_steps):
        one_step()
    if dist.is_initialized():
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # --- measured --------------------------------------------------------
    step_samples, pipe_samples, loss_samples = [], [], []
    for _ in range(rc.measure_steps):
        if dist.is_initialized():
            dist.barrier()
        t0 = time.perf_counter()
        pipe_ms, loss = one_step()
        if dist.is_initialized():
            dist.barrier()
        step_samples.append((time.perf_counter() - t0) * 1e3)
        pipe_samples.append(pipe_ms)
        if loss is not None:
            loss_samples.append(loss)

    peak = (torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)

    step_samples.sort()
    pipe_samples.sort()
    med_step = step_samples[len(step_samples) // 2]
    med_pipe = pipe_samples[len(pipe_samples) // 2]

    rec = {
        "schedule": rc.schedule,
        "n_microbatches": rc.n_microbatches,
        "v": rc.stages_per_rank,
        "micro_batch_size": rc.micro_batch_size,
        "global_batch_size": global_bs,
        "p_world": world,
        "num_stages": num_stages,
        "layers_per_stage": partition_layers(cfg.n_layer, num_stages),
        "rank": rank,
        "dtype": rc.dtype,
        "model": cfg.name,
        "n_layer": cfg.n_layer,
        "d_model": cfg.d_model,
        "seq_len": cfg.seq_len,
        "corpus": stream.corpus,
        "is_real_data": stream.is_real,
        "device_name": (torch.cuda.get_device_name(device)
                        if device.type == "cuda" else "cpu"),
        "step_ms_median": med_step,
        "step_ms_min": step_samples[0],
        "step_ms_p90": step_samples[int(0.9 * (len(step_samples) - 1))],
        "pipe_ms_median": med_pipe,
        "peak_mem_bytes": peak,
        "tokens_per_s": (global_bs * cfg.seq_len) / (med_step / 1e3),
        "loss_mean": (sum(loss_samples) / len(loss_samples)) if loss_samples else None,
        "loss_first": loss_samples[0] if loss_samples else None,
        "loss_last": loss_samples[-1] if loss_samples else None,
        "measure_steps": rc.measure_steps,
        "warmup_steps": rc.warmup_steps,
        "activation_checkpointing": cfg.activation_checkpointing,
    }

    del sched, stages, mods, params, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def gather_records(rec: Dict, world: int) -> List[Dict]:
    """Collect every rank's record on rank 0."""
    if not dist.is_initialized() or world == 1:
        return [rec]
    box: List[Optional[Dict]] = [None] * world
    dist.all_gather_object(box, rec)
    return [r for r in box if r is not None]


def reduce_across_ranks(records: List[Dict]) -> Dict:
    """One row per configuration: makespan = slowest rank, memory = worst rank."""
    live = [r for r in records if "skipped" not in r]
    if not live:
        return records[0]
    base = dict(live[0])
    base["step_ms_median"] = max(r["step_ms_median"] for r in live)
    base["pipe_ms_median"] = max(r["pipe_ms_median"] for r in live)
    base["peak_mem_bytes_max"] = max(r["peak_mem_bytes"] for r in live)
    base["peak_mem_bytes_per_rank"] = [r["peak_mem_bytes"] for r in live]
    base["step_ms_per_rank"] = [r["step_ms_median"] for r in live]
    base["tokens_per_s"] = (base["global_batch_size"] * base["seq_len"]) / (
        base["step_ms_median"] / 1e3)
    losses = [r["loss_mean"] for r in live if r.get("loss_mean") is not None]
    base["loss_mean"] = losses[0] if losses else None
    base.pop("rank", None)
    base.pop("peak_mem_bytes", None)
    return base
