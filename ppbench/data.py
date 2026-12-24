"""Real training data: WikiText-103 (raw) tokenised with the GPT-2 BPE.

The corpus is downloaded from the Hugging Face Hub, tokenised once, and cached
as a flat uint16 memmap so that every subsequent run reads the identical token
stream. Batches are drawn deterministically from that stream, so two runs with
the same seed feed byte-identical inputs to every schedule -- which is what
makes a throughput comparison between schedules meaningful.

There is a `smoke` corpus for plumbing tests on a machine with no GPU and no
network. It produces random token ids. Any result produced from it is tagged
`corpus="smoke"` and `is_real_data=False`, and `aggregate.py` refuses to let
such rows into the published results table.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

DEFAULT_CACHE = Path(os.environ.get("PPBENCH_CACHE", "./data_cache"))

_HF_DATASETS = {
    # name -> (hf path, hf config, split)
    "wikitext103": ("wikitext", "wikitext-103-raw-v1", "train"),
    "wikitext2": ("wikitext", "wikitext-2-raw-v1", "train"),
}


def _cache_path(name: str, max_tokens: int, cache_dir: Path) -> Path:
    return cache_dir / f"{name}_gpt2_{max_tokens}.bin"


def build_token_cache(name: str = "wikitext103",
                      max_tokens: int = 4_000_000,
                      cache_dir: Path = DEFAULT_CACHE) -> Path:
    """Download + tokenise the corpus once. Returns the path to the memmap.

    Requires `datasets` and `transformers`, and network access on first call.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = _cache_path(name, max_tokens, cache_dir)
    if out.exists():
        return out

    if name not in _HF_DATASETS:
        raise ValueError(f"unknown corpus {name!r}; known: {list(_HF_DATASETS)}")

    from datasets import load_dataset          # noqa: PLC0415
    from transformers import AutoTokenizer      # noqa: PLC0415

    path, config, split = _HF_DATASETS[name]
    print(f"[data] downloading {path}/{config}:{split} ...", flush=True)
    ds = load_dataset(path, config, split=split)
    tok = AutoTokenizer.from_pretrained("gpt2")

    buf = np.empty(max_tokens, dtype=np.uint16)
    n = 0
    eot = tok.eos_token_id
    for rec in ds:
        line = rec["text"]
        if not line.strip():
            continue
        ids = tok(line, add_special_tokens=False)["input_ids"]
        ids.append(eot)
        take = min(len(ids), max_tokens - n)
        if take <= 0:
            break
        buf[n:n + take] = np.asarray(ids[:take], dtype=np.uint16)
        n += take
        if n >= max_tokens:
            break

    if n < max_tokens:
        buf = buf[:n]
    tmp = out.with_suffix(".tmp")
    buf.tofile(tmp)
    tmp.rename(out)
    print(f"[data] cached {n:,} tokens -> {out}", flush=True)
    return out


class TokenStream:
    """Deterministic batch sampler over a flat token array."""

    def __init__(self, tokens: np.ndarray, seq_len: int, seed: int = 1234,
                 corpus: str = "wikitext103", is_real: bool = True):
        self.tokens = tokens
        self.seq_len = seq_len
        self.corpus = corpus
        self.is_real = is_real
        self._rng = np.random.default_rng(seed)
        if len(tokens) < seq_len + 1:
            raise ValueError("token stream shorter than one sequence")

    def batch(self, batch_size: int, device: str = "cpu"
              ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (input_ids, targets), both LongTensor[batch_size, seq_len]."""
        hi = len(self.tokens) - self.seq_len - 1
        starts = self._rng.integers(0, hi, size=batch_size)
        x = np.stack([self.tokens[s:s + self.seq_len] for s in starts])
        y = np.stack([self.tokens[s + 1:s + 1 + self.seq_len] for s in starts])
        return (torch.from_numpy(x.astype(np.int64)).to(device),
                torch.from_numpy(y.astype(np.int64)).to(device))

    def fixed_batch(self, batch_size: int, device: str = "cpu"):
        """A batch that never changes -- used so every schedule sees identical input."""
        if not hasattr(self, "_fixed"):
            self._fixed = self.batch(batch_size, device="cpu")
        x, y = self._fixed
        return x.to(device), y.to(device)


def get_stream(corpus: str, seq_len: int, max_tokens: int = 4_000_000,
               seed: int = 1234, cache_dir: Path = DEFAULT_CACHE,
               vocab_size: int = 50257) -> TokenStream:
    """Entry point used by every script."""
    if corpus == "smoke":
        print("[data] WARNING: synthetic smoke corpus -- results are NOT publishable",
              flush=True)
        rng = np.random.default_rng(seed)
        toks = rng.integers(0, min(vocab_size, 65535), size=max(50_000, 50 * seq_len),
                            dtype=np.uint16)
        return TokenStream(toks, seq_len, seed, corpus="smoke", is_real=False)

    path = build_token_cache(corpus, max_tokens, cache_dir)
    toks = np.fromfile(path, dtype=np.uint16)
    return TokenStream(toks, seq_len, seed, corpus=corpus, is_real=True)
