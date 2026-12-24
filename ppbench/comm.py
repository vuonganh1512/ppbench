"""Measured inter-stage communication cost.

The analytic model needs T_comm: the time to move one microbatch's activation
tensor across a stage boundary. Rather than assume a bandwidth, we send the
*exact* tensor shape the pipeline sends, over the *same* process group, and
time it.

On a 2xT4 Kaggle node the two cards sit on PCIe with no NVLink, so this number
is large relative to compute -- which is precisely the regime where the paper
predicts interleaving loses to the Zero-Bubble schedules.
"""
from __future__ import annotations

import time
from typing import Dict, List

import torch
import torch.distributed as dist


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_p2p(shape, dtype: torch.dtype, device: torch.device,
                rank: int, world: int, repeats: int = 50,
                warmup: int = 10) -> Dict:
    """Round-trip a tensor of `shape` between rank 0 and rank 1 and time it.

    Returns the one-way transfer time (half the round trip), which is what a
    single inter-stage hand-off costs.
    """
    if world < 2:
        return {"skipped": "need >= 2 ranks"}

    buf = torch.empty(*shape, dtype=dtype, device=device)
    peer = 1 if rank == 0 else 0

    def round_trip():
        if rank == 0:
            dist.send(buf, dst=1)
            dist.recv(buf, src=1)
        elif rank == 1:
            dist.recv(buf, src=0)
            dist.send(buf, dst=0)

    if rank in (0, 1):
        for _ in range(warmup):
            round_trip()
        _sync(device)
        dist.barrier()
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            round_trip()
            _sync(device)
            samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
        rt = samples[len(samples) // 2]
    else:
        dist.barrier()
        rt = float("nan")

    dist.barrier()
    nbytes = buf.numel() * buf.element_size()
    one_way = rt / 2.0
    return {
        "shape": list(shape),
        "dtype": str(dtype).replace("torch.", ""),
        "bytes": nbytes,
        "round_trip_ms": rt,
        "T_comm_ms": one_way,
        "achieved_GB_s": (nbytes / 1e9) / (one_way / 1e3) if one_way else float("nan"),
        "repeats": repeats,
    }


def sweep_activation_sizes(seq_len: int, d_models: List[int],
                           micro_batch_sizes: List[int],
                           device: torch.device, rank: int, world: int,
                           dtype: torch.dtype = torch.float32) -> List[Dict]:
    """Measure T_comm across the activation shapes the model configs produce.

    Varying d_model and micro-batch size is a *physical* way to sweep the
    communication-to-compute ratio: it changes how many bytes cross the PCIe
    link per microbatch without changing anything about the schedule.
    """
    out = []
    for d in d_models:
        for b in micro_batch_sizes:
            rec = measure_p2p((b, seq_len, d), dtype, device, rank, world)
            rec.update({"d_model": d, "micro_batch_size": b, "seq_len": seq_len})
            out.append(rec)
    return out


def nccl_env_report() -> Dict:
    """What the interconnect actually is -- goes in the paper's setup section."""
    rep = {"cuda_available": torch.cuda.is_available(),
           "device_count": torch.cuda.device_count()}
    if torch.cuda.is_available():
        rep["devices"] = [torch.cuda.get_device_name(i)
                          for i in range(torch.cuda.device_count())]
        caps = []
        for i in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(i)
            caps.append(f"sm_{major}{minor}")
        rep["compute_capability"] = caps
        rep["bf16_supported"] = torch.cuda.is_bf16_supported()
        p2p = {}
        for i in range(torch.cuda.device_count()):
            for j in range(torch.cuda.device_count()):
                if i != j:
                    try:
                        p2p[f"{i}->{j}"] = torch.cuda.can_device_access_peer(i, j)
                    except Exception as e:      # pragma: no cover
                        p2p[f"{i}->{j}"] = f"error: {e}"
        rep["p2p_access"] = p2p
        try:
            rep["nccl_version"] = ".".join(map(str, torch.cuda.nccl.version()))
        except Exception:
            rep["nccl_version"] = "unknown"
    return rep
