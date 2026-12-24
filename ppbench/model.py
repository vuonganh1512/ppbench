"""A GPT-2 style decoder, written so that any contiguous slice of it can be
materialised on its own.

Only the chunk belonging to the local pipeline stage is ever constructed, which
matters on a 16 GB card: building the whole model on every rank and then
throwing most of it away wastes memory we do not have.

Every chunk has the signature Tensor -> Tensor so that
torch.distributed.pipelining can send activations between stages without any
special casing:

    stage 0        : LongTensor[B, S]  (token ids)   -> FloatTensor[B, S, D]
    middle stages  : FloatTensor[B, S, D]            -> FloatTensor[B, S, D]
    last stage     : FloatTensor[B, S, D]            -> FloatTensor[B, S, V] (logits)
"""
from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.d_head = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q = q.view(B, S, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, S, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, S, self.n_head, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, S, D)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.proj = nn.Linear(cfg.d_ff, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.gelu(self.fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Embed(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.register_buffer(
            "pos_ids", torch.arange(cfg.seq_len).unsqueeze(0), persistent=False
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        S = idx.shape[1]
        return self.tok(idx) + self.pos(self.pos_ids[:, :S])


class Head(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.ln_f(x))


class Chunk(nn.Module):
    """One pipeline stage: an optional embedding, some blocks, an optional head."""

    def __init__(self, cfg: ModelConfig, n_blocks: int,
                 with_embed: bool, with_head: bool):
        super().__init__()
        self.cfg = cfg
        self.embed = Embed(cfg) if with_embed else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(n_blocks)])
        self.head = Head(cfg) if with_head else None
        self.use_ckpt = cfg.activation_checkpointing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embed is not None:
            x = self.embed(x)
        for blk in self.blocks:
            if self.use_ckpt and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        if self.head is not None:
            x = self.head(x)
        return x


def partition_layers(n_layer: int, num_stages: int) -> List[int]:
    """Split n_layer blocks across num_stages as evenly as possible.

    Earlier stages take the extra block when the split is uneven, which matches
    the common Megatron-style partitioning.
    """
    base, rem = divmod(n_layer, num_stages)
    return [base + (1 if i < rem else 0) for i in range(num_stages)]


def build_chunk(cfg: ModelConfig, stage_index: int, num_stages: int,
                seed: int = 1234) -> Chunk:
    """Materialise ONLY the chunk for `stage_index`.

    The generator is re-seeded per stage so that a given (cfg, stage_index)
    always produces the same weights regardless of which rank builds it.
    """
    assert 0 <= stage_index < num_stages
    parts = partition_layers(cfg.n_layer, num_stages)
    torch.manual_seed(seed + 1000 * stage_index)
    chunk = Chunk(
        cfg,
        n_blocks=parts[stage_index],
        with_embed=(stage_index == 0),
        with_head=(stage_index == num_stages - 1),
    )
    _init_weights(chunk, cfg)
    return chunk


def _init_weights(module: nn.Module, cfg: ModelConfig):
    for name, p in module.named_parameters():
        if p.dim() >= 2:
            std = 0.02
            # GPT-2 scaled init on residual projections
            if name.endswith("proj.weight"):
                std = 0.02 / math.sqrt(2 * cfg.n_layer)
            nn.init.normal_(p, mean=0.0, std=std)
        elif "bias" in name:
            nn.init.zeros_(p)


def build_middle_chunk(cfg: ModelConfig, n_blocks: int, seed: int = 1234) -> Chunk:
    """Build a chunk of EXACTLY `n_blocks` transformer blocks, no embed, no head.

    This is what the per-pass profiler needs. Going through `build_chunk` with a
    (stage_index, num_stages) pair does NOT do this: the partition splits
    cfg.n_layer across the stages, so asking for stage 1 of 3 on a 12-layer
    config yields 4 blocks, not 12. Profiling that silently measured the wrong
    stage depth, so the profiler builds the chunk directly instead.
    """
    assert n_blocks >= 1, "a middle stage must hold at least one block"
    torch.manual_seed(seed)
    chunk = Chunk(cfg, n_blocks=n_blocks, with_embed=False, with_head=False)
    _init_weights(chunk, cfg)
    return chunk


def stage_io_shapes(cfg: ModelConfig, stage_index: int, num_stages: int,
                    micro_batch_size: int) -> Tuple[tuple, tuple, torch.dtype, torch.dtype]:
    """(input_shape, output_shape, input_dtype, output_dtype) for a stage.

    Needed to give PipelineStage explicit example tensors, which avoids a
    tracing pass and keeps stage construction cheap.
    """
    B, S, D, V = micro_batch_size, cfg.seq_len, cfg.d_model, cfg.vocab_size
    in_shape = (B, S) if stage_index == 0 else (B, S, D)
    in_dtype = torch.long if stage_index == 0 else torch.float32
    out_shape = (B, S, V) if stage_index == num_stages - 1 else (B, S, D)
    return in_shape, out_shape, in_dtype, torch.float32


def activation_bytes_per_microbatch(cfg: ModelConfig, micro_batch_size: int,
                                    dtype_bytes: int = 4) -> int:
    """Bytes of hidden state crossing one inter-stage boundary, per microbatch.

    This is the quantity the inter-stage p2p transfer actually moves, and it is
    what `comm.py` benchmarks to obtain a measured T_comm.
    """
    return micro_batch_size * cfg.seq_len * cfg.d_model * dtype_bytes


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1)
    )
