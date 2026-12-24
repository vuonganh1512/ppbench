"""Launcher. Works three ways, all from the same code:

    torchrun --nproc_per_node=2 -m ppbench.runner --model M
    python -m ppbench.runner --model M --spawn            # notebook friendly
    python -m ppbench.runner --model M --spawn --device cpu --backend gloo --corpus smoke

The `--spawn` path is what a Kaggle notebook uses: torchrun inside a notebook
cell is awkward, torch.multiprocessing.spawn is not.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .config import (ModelConfig, RunConfig, MODEL_PRESETS, ALL_SCHEDULES,
                     SINGLE_STAGE_SCHEDULES)
from .bench import run_one, gather_records, reduce_across_ranks, validate
from .comm import measure_p2p, nccl_env_report
from .data import get_stream
from .passes import measure_passes, predict_schedule


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser("ppbench")
    ap.add_argument("--model", default="M", choices=list(MODEL_PRESETS))
    ap.add_argument("--schedules", default="all",
                    help="comma list, or 'all'")
    ap.add_argument("--microbatches", default="4,8,16",
                    help="comma list of m values")
    ap.add_argument("--micro-batch-size", type=int, default=2)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--n-layer", type=int, default=None)
    ap.add_argument("--vocab-size", type=int, default=None,
                    help="override vocab (CPU smoke tests only)")
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--n-head", type=int, default=None)
    ap.add_argument("--activation-checkpointing", action="store_true")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--corpus", default="wikitext103",
                    choices=["wikitext103", "wikitext2", "smoke"])
    ap.add_argument("--max-tokens", type=int, default=4_000_000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--backend", default=None, help="nccl | gloo (auto)")
    ap.add_argument("--spawn", action="store_true",
                    help="use mp.spawn instead of torchrun")
    ap.add_argument("--nproc", type=int, default=None,
                    help="world size when using --spawn")
    ap.add_argument("--skip-comm", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true",
                    help="risky: a mid-schedule failure usually deadlocks peers")
    ap.add_argument("--preflight", action="store_true",
                    help="tiny 2-step run of every schedule to prove the node works")
    return ap


def resolve_model(args) -> ModelConfig:
    cfg = MODEL_PRESETS[args.model]
    over = {}
    if args.seq_len:
        over["seq_len"] = args.seq_len
    if args.n_layer:
        over["n_layer"] = args.n_layer
    if args.vocab_size:
        over["vocab_size"] = args.vocab_size
    if args.d_model:
        over["d_model"] = args.d_model
        over["d_ff"] = 4 * args.d_model
    if args.n_head:
        over["n_head"] = args.n_head
    d = over.get("d_model", cfg.d_model)
    h = over.get("n_head", cfg.n_head)
    if d % h:                      # keep the config self-consistent
        over["n_head"] = max(1, d // 64)
        while d % over["n_head"]:
            over["n_head"] -= 1
    if args.activation_checkpointing:
        over["activation_checkpointing"] = True
    return replace(cfg, **over) if over else cfg


def plan(args, world: int):
    """Enumerate every (schedule, m, v) worth running on this world size."""
    scheds = (ALL_SCHEDULES if args.schedules == "all"
              else [s.strip() for s in args.schedules.split(",")])
    ms = ([2 * world] if args.preflight
          else [int(x) for x in args.microbatches.split(",")])
    jobs = []
    for s in scheds:
        vs = [1] if s in SINGLE_STAGE_SCHEDULES else ([2] if s == "ZBVZeroBubble"
                                                      else [2, 4])
        for v in vs:
            for m in ms:
                why = validate(s, world, m, v)
                jobs.append({"schedule": s, "m": m, "v": v, "skip": why})
    return jobs


def worker(rank: int, world: int, args):
    backend = args.backend or ("nccl" if args.device == "cuda" else "gloo")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world,
                                timeout=__import__("datetime").timedelta(minutes=30))
    if args.device == "cuda":
        torch.cuda.set_device(rank % torch.cuda.device_count())

    if args.preflight:
        args.warmup, args.steps = 1, 2
    cfg = resolve_model(args)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or time.strftime("%Y%m%d-%H%M%S")
    device = (torch.device(f"cuda:{rank % torch.cuda.device_count()}")
              if args.device == "cuda" else torch.device("cpu"))

    stream = get_stream(args.corpus, cfg.seq_len, args.max_tokens, args.seed)

    if rank == 0:
        env = nccl_env_report()
        env.update({"host": socket.gethostname(), "world": world,
                    "backend": backend, "torch": torch.__version__,
                    "python": sys.version.split()[0],
                    "model": asdict(cfg), "args": vars(args)})
        (outdir / f"env_{tag}.json").write_text(json.dumps(env, indent=2))
        print(json.dumps({k: env[k] for k in ("devices", "p2p_access",
                                              "bf16_supported")
                          if k in env}, indent=2), flush=True)

    # ---- measured inter-stage transfer cost -----------------------------
    comm_rec = None
    if not args.skip_comm and world >= 2:
        dtype = torch.float32
        comm_rec = measure_p2p((args.micro_batch_size, cfg.seq_len, cfg.d_model),
                               dtype, device, rank, world)
        if rank == 0:
            (outdir / f"comm_{tag}.json").write_text(json.dumps(comm_rec, indent=2))
            print(f"[comm] T_comm = {comm_rec['T_comm_ms']:.3f} ms for "
                  f"{comm_rec['bytes']/1e6:.1f} MB "
                  f"({comm_rec['achieved_GB_s']:.2f} GB/s)", flush=True)

    # ---- schedule benchmark ---------------------------------------------
    jobs = plan(args, world)
    path = outdir / f"runs_{tag}.jsonl"
    fh = open(path, "a") if rank == 0 else None

    for j in jobs:
        if j["skip"]:
            if rank == 0:
                print(f"[skip] {j['schedule']} m={j['m']} v={j['v']}: {j['skip']}",
                      flush=True)
            continue
        rc = RunConfig(schedule=j["schedule"], n_microbatches=j["m"],
                       micro_batch_size=args.micro_batch_size,
                       stages_per_rank=j["v"], dtype=args.dtype,
                       warmup_steps=args.warmup, measure_steps=args.steps,
                       seed=args.seed, backend=backend, device=args.device,
                       data=args.corpus, max_tokens_cache=args.max_tokens)
        dist.barrier()
        try:
            rec = run_one(cfg, rc, rank, world, stream=stream)
        except Exception:
            # A rank that dies mid-schedule leaves its peers blocked in a p2p
            # recv, so "continue to the next config" would deadlock rather than
            # recover. Fail loudly with the offending config instead.
            import traceback
            print(f"\n[rank {rank}] FAILED on {j['schedule']} m={j['m']} "
                  f"v={j['v']}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            if not args.continue_on_error:
                raise
            rec = {"skipped": f"error on rank {rank}",
                   "schedule": j["schedule"], "n_microbatches": j["m"],
                   "v": j["v"], "rank": rank}
        recs = gather_records(rec, world)
        if rank == 0:
            row = reduce_across_ranks(recs)
            if comm_rec:
                row["T_comm_measured_ms"] = comm_rec["T_comm_ms"]
                row["comm_bytes"] = comm_rec["bytes"]
            row["tag"] = tag
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if "skipped" in row:
                print(f"[fail] {row['schedule']} m={row['n_microbatches']} "
                      f"v={row['v']}: {row['skipped']}", flush=True)
            else:
                print(f"[ok]   {row['schedule']:<22} m={row['n_microbatches']:<3} "
                      f"v={row['v']}  step={row['step_ms_median']:8.2f} ms  "
                      f"tok/s={row['tokens_per_s']:9.0f}  "
                      f"mem={row['peak_mem_bytes_max']/2**30:5.2f} GiB  "
                      f"loss={row['loss_mean']}", flush=True)

    if fh:
        fh.close()
        print(f"\n[done] wrote {path}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def main(argv=None):
    args = build_argparser().parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; rerun with --device cpu --backend gloo "
              "--corpus smoke for a plumbing test.", file=sys.stderr)
        sys.exit(2)

    if args.spawn or "RANK" not in os.environ:
        world = args.nproc or (torch.cuda.device_count()
                               if args.device == "cuda" else 2)
        if world < 2:
            print(f"world size {world} < 2: pipeline parallelism needs >= 2 ranks",
                  file=sys.stderr)
            sys.exit(2)
        mp.spawn(worker, args=(world, args), nprocs=world, join=True)
    else:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        worker(rank, world, args)


if __name__ == "__main__":
    main()
