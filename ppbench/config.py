"""Configuration objects for ppbench.

Everything the benchmark needs is described by two dataclasses so that a run is
fully reproducible from a single JSON blob written next to its results.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class ModelConfig:
    """A GPT-2 style decoder-only transformer.

    Defaults are GPT-2 small. The presets in `MODEL_PRESETS` are the
    configurations used in the paper.
    """

    name: str = "gpt2-small"
    n_layer: int = 12
    d_model: int = 768
    n_head: int = 12
    d_ff: Optional[int] = None          # defaults to 4 * d_model
    vocab_size: int = 50257             # GPT-2 BPE
    seq_len: int = 512
    dropout: float = 0.0                # 0.0 -> deterministic timing
    tie_embeddings: bool = True
    activation_checkpointing: bool = False

    def __post_init__(self):
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
        assert self.d_model % self.n_head == 0, "d_model must be divisible by n_head"

    @property
    def n_params(self) -> int:
        """Parameter count (embeddings included, tying respected)."""
        d, f, v, L = self.d_model, self.d_ff, self.vocab_size, self.n_layer
        per_layer = 4 * d * d + 4 * d + 2 * d * f + f + d + 4 * d  # attn + mlp + 2 LN
        emb = v * d + self.seq_len * d
        head = 0 if self.tie_embeddings else v * d
        return L * per_layer + emb + head + 2 * d

    def flops_per_token_fwd(self) -> int:
        """Analytic forward FLOPs per token (2*params for matmuls + attention)."""
        d, L, s = self.d_model, self.n_layer, self.seq_len
        mm = 2 * (12 * L * d * d)
        attn = 2 * (2 * L * s * d)
        return mm + attn


@dataclass
class RunConfig:
    """One measured configuration."""

    schedule: str = "1F1B"
    n_microbatches: int = 8
    micro_batch_size: int = 2
    stages_per_rank: int = 1            # v (virtual pipeline depth)
    dtype: str = "fp16"                 # fp16 | fp32 | bf16 (bf16 NOT on T4)
    warmup_steps: int = 5
    measure_steps: int = 20
    seed: int = 1234
    backend: str = "nccl"               # nccl on GPU, gloo for the CPU smoke test
    device: str = "cuda"                # cuda | cpu
    data: str = "wikitext103"           # real corpus; see data.py
    max_tokens_cache: int = 4_000_000   # tokens to pull from the corpus

    def key(self) -> str:
        return (f"{self.schedule}_m{self.n_microbatches}_v{self.stages_per_rank}"
                f"_mb{self.micro_batch_size}_{self.dtype}")


MODEL_PRESETS = {
    # Fits comfortably on a single 16 GB T4 when split over 2 stages, fp16.
    "S": ModelConfig(name="S", n_layer=12, d_model=768,  n_head=12, seq_len=512),
    "M": ModelConfig(name="M", n_layer=24, d_model=1024, n_head=16, seq_len=512),
    # L is intended for >=24 GB cards; on T4 use micro_batch_size=1.
    "L": ModelConfig(name="L", n_layer=24, d_model=1536, n_head=16, seq_len=512),
    # Deliberately communication-heavy: wide hidden state crossing the boundary.
    "Wide": ModelConfig(name="Wide", n_layer=8, d_model=2048, n_head=16, seq_len=512),
    # Deliberately communication-light relative to compute.
    "Deep": ModelConfig(name="Deep", n_layer=32, d_model=512, n_head=8, seq_len=512),
}

# Schedules exposed by torch.distributed.pipelining, grouped by how many
# model chunks each rank must hold.
SINGLE_STAGE_SCHEDULES = ["GPipe", "1F1B"]
MULTI_STAGE_SCHEDULES = [
    "Interleaved1F1B",
    "LoopedBFS",
    "InterleavedZeroBubble",
    "ZBVZeroBubble",
]
ALL_SCHEDULES = SINGLE_STAGE_SCHEDULES + MULTI_STAGE_SCHEDULES


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: asdict(o)
                  if dataclasses.is_dataclass(o) else str(o))
