"""The engine: one scheduler, one paged KV cache, one model, stepped one iteration at a time."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import torch

from .blocks import BlockAllocator
from .model import KVCache, Qwen2, make_attn_batch
from .radix import RadixCache
from .scheduler import Scheduler, Sequence


@dataclass
class EngineStats:
    prefill_steps: int = 0
    decode_steps: int = 0
    prefill_time: float = 0.0
    decode_time: float = 0.0
    prompt_tokens: int = 0  # tokens fed to admission (prompts, and recomputed outputs after preemption)
    cached_tokens: int = 0  # of those, served from the prefix cache
    computed_tokens: int = 0  # tokens the model actually ran in prefill steps
    peak_blocks_used: int = 0
    decode_batch_sizes: list[int] = field(default_factory=list)


def device_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class Engine:
    def __init__(
        self,
        model: Qwen2,
        num_blocks: int,
        block_size: int = 16,
        max_num_seqs: int = 64,
        max_prefill_tokens: int = 4096,
        prefix_cache: bool = True,
    ):
        p = next(model.parameters())
        self.model, self.device, self.dtype = model, p.device, p.dtype
        self.block_size = block_size
        self.cache = KVCache(model.cfg, num_blocks, block_size, p.dtype, p.device)
        self.allocator = BlockAllocator(num_blocks)
        self.radix = RadixCache(self.allocator, block_size) if prefix_cache else None
        self.scheduler = Scheduler(self.allocator, block_size, self.radix, max_num_seqs, max_prefill_tokens, model.cfg.eos_token_ids)
        self.stats = EngineStats()
        self._ids = itertools.count()

    @classmethod
    def with_kv_budget(cls, model: Qwen2, kv_bytes: int, block_size: int = 16, **kw) -> Engine:
        per_block = model.cfg.kv_bytes_per_token(next(model.parameters()).element_size()) * block_size
        return cls(model, max(1, kv_bytes // per_block), block_size, **kw)

    def add_request(self, prompt: list[int], max_new_tokens: int, ignore_eos: bool = True, arrival: float | None = None) -> Sequence:
        if not prompt:
            raise ValueError("empty prompt")
        if len(prompt) + max_new_tokens > self.model.cfg.max_position:
            raise ValueError("prompt + max_new_tokens exceeds the model's context length")
        seq = Sequence(next(self._ids), list(prompt), max_new_tokens, ignore_eos, time.perf_counter() if arrival is None else arrival)
        self.scheduler.add(seq)
        return seq

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def step(self) -> list[Sequence]:
        """Run one iteration (a prefill or a decode step); return the sequences that finished."""
        sched = self.scheduler
        batch = sched.schedule()
        if batch is None:
            if sched.waiting:
                raise RuntimeError("a waiting request cannot be admitted (KV cache too small)")
            return []
        t0 = time.perf_counter()
        starts, ends = sched.step_inputs(batch)
        if batch.kind == "prefill":
            self.stats.prompt_tokens += sum(ends)
            self.stats.cached_tokens += sum(starts)
            self.stats.computed_tokens += sum(e - s for s, e in zip(starts, ends))
        ids = [t for seq, s, e in zip(batch.seqs, starts, ends) for t in seq.tokens[s:e]]
        attn = make_attn_batch([s.block_table for s in batch.seqs], starts, ends, self.block_size, self.device)
        logits = self.model(torch.tensor(ids, dtype=torch.long, device=self.device), attn, self.cache)
        next_tokens = logits.argmax(-1).tolist()  # greedy; .tolist() also waits for the device
        now = time.perf_counter()
        self.stats.peak_blocks_used = max(self.stats.peak_blocks_used, self.allocator.num_used)
        if batch.kind == "prefill":
            self.stats.prefill_steps += 1
            self.stats.prefill_time += now - t0
        else:
            self.stats.decode_steps += 1
            self.stats.decode_time += now - t0
            self.stats.decode_batch_sizes.append(len(batch.seqs))
        return sched.postprocess(batch, next_tokens, now)

    def generate(self, prompts: list[list[int]], max_new_tokens: int, ignore_eos: bool = False) -> list[list[int]]:
        """Greedy-decode a list of prompts to completion and return each one's new tokens."""
        seqs = [self.add_request(p, max_new_tokens, ignore_eos) for p in prompts]
        while self.has_work():
            self.step()
        return [s.output for s in seqs]
