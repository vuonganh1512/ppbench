#!/usr/bin/env python3
"""Print exactly what hardware and software this node has. Run this first."""
import json, platform, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from ppbench.comm import nccl_env_report

rep = nccl_env_report()
rep.update({
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "platform": platform.platform(),
})
try:
    import torch.distributed.pipelining.schedules as S
    rep["schedules_available"] = sorted(n for n in dir(S) if n.startswith("Schedule"))
except Exception as e:
    rep["schedules_available"] = f"ERROR: {e}"

print(json.dumps(rep, indent=2))

n = rep.get("device_count", 0)
print("\n--- verdict ---")
if not rep["cuda_available"]:
    print("No CUDA. You can still run the CPU plumbing test:")
    print("  python -m ppbench.runner --spawn --nproc 2 --device cpu "
          "--backend gloo --corpus smoke --model S --n-layer 2 --seq-len 64 "
          "--micro-batch-size 1 --microbatches 4 --steps 3 --warmup 1")
elif n < 2:
    print(f"{n} GPU visible. Pass 1 (per-pass timing) works; the schedule "
          "benchmark needs >= 2 GPUs.")
else:
    print(f"{n} GPUs visible -> pipeline size p={n}. All schedules runnable.")
    if not rep.get("bf16_supported", False):
        print("bf16 NOT supported on this card (expected on T4) -> use --dtype fp16.")
