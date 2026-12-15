"""Iteration-level scheduler: continuous batching with separate prefill and decode steps.

Every engine step is either a *prefill* step, which runs the uncached part of newly admitted
prompts, or a *decode* step, which advances every running sequence by one token. Sequences join
and leave the running batch between steps, so a finished sequence frees its slot right away
instead of waiting for the rest of a static batch.

Admission is prefill-first (as in vLLM's original scheduler): while requests wait and fit, the
next step is a prefill. A prompt is admitted only with all the blocks its prompt needs, plus one
free block per running sequence so the next decode step can grow each of them. When decode runs
out of blocks anyway, the most recently admitted sequence is preempted: its blocks go to the prefix
cache (when enabled) and back to the pool, and it rejoins the front of the queue to be recomputed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from .blocks import BlockAllocator, blocks_needed
from .radix import RadixCache


class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass(eq=False)
class Sequence:
    seq_id: int
    prompt: list[int]
    max_new_tokens: int
    ignore_eos: bool = True
    arrival: float = 0.0
    output: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    num_computed: int = 0  # tokens whose keys and values are in the cache
    num_cached_tokens: int = 0  # prompt tokens served from the prefix cache (summed over admissions)
    num_preemptions: int = 0
    status: Status = Status.WAITING
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output


@dataclass
class Batch:
    kind: str  # "prefill" or "decode"
    seqs: list[Sequence]


class Scheduler:
    def __init__(
        self,
        allocator: BlockAllocator,
        block_size: int,
        radix: RadixCache | None = None,
        max_num_seqs: int = 64,
        max_prefill_tokens: int = 4096,
        eos_token_ids: tuple[int, ...] = (),
    ):
        self.allocator = allocator
        self.block_size = block_size
        self.radix = radix
        self.max_num_seqs = max_num_seqs
        self.max_prefill_tokens = max_prefill_tokens
        self.eos_token_ids = set(eos_token_ids)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        if blocks_needed(len(seq.prompt) + seq.max_new_tokens, self.block_size) > self.allocator.num_blocks:
            raise ValueError(f"request {seq.seq_id} needs more KV blocks than the whole cache holds")
        seq.status = Status.WAITING
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    # -- block bookkeeping -------------------------------------------------------------------

    def _ensure_free(self, n: int) -> bool:
        short = n - self.allocator.num_free
        if short > 0 and self.radix is not None:
            self.radix.evict(short)
        return self.allocator.num_free >= n

    def _release(self, seq: Sequence) -> None:
        for b in seq.block_table:
            self.allocator.decref(b)
        seq.block_table = []

    def _cache(self, seq: Sequence) -> None:
        if self.radix is not None and seq.num_computed:
            self.radix.insert(seq.tokens[: seq.num_computed], seq.block_table)

    def _preempt(self, seq: Sequence) -> None:
        self._cache(seq)
        self._release(seq)
        seq.num_computed = 0
        seq.status = Status.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    # -- scheduling ----------------------------------------------------------------------------

    def schedule(self) -> Batch | None:
        batch = self._schedule_prefill()
        if batch is not None:
            return batch
        return self._schedule_decode()

    def _schedule_prefill(self) -> Batch | None:
        bs = self.block_size
        admitted: list[Sequence] = []
        budget = self.max_prefill_tokens
        while self.waiting and len(self.running) + len(admitted) < self.max_num_seqs:
            seq = self.waiting[0]
            tokens = seq.tokens
            matched: list[int] = []
            if self.radix is not None:
                # Leave at least the last token uncached: its logits are needed to sample.
                matched = self.radix.match(tokens[: (len(tokens) - 1) // bs * bs])
            n_new = len(tokens) - len(matched) * bs
            if admitted and n_new > budget:
                break  # a prompt longer than the whole budget still runs, but alone
            for b in matched:
                self.allocator.incref(b)
            need = blocks_needed(len(tokens), bs) - len(matched)
            headroom = len(self.running) + len(admitted) + 1  # one growth block per running sequence
            alone = not self.running and not admitted
            if not (self._ensure_free(need + headroom) or (alone and self._ensure_free(need))):
                for b in matched:
                    self.allocator.decref(b)
                break
            seq.block_table = matched + [self.allocator.allocate() for _ in range(need)]
            seq.num_computed = len(matched) * bs
            seq.num_cached_tokens += seq.num_computed
            seq.status = Status.RUNNING
            self.waiting.popleft()
            admitted.append(seq)
            budget -= n_new
        if not admitted:
            return None
        self.running.extend(admitted)
        return Batch("prefill", admitted)

    def _schedule_decode(self) -> Batch | None:
        bs = self.block_size
        queue = list(self.running)
        kept: list[Sequence] = []
        while queue:
            seq = queue.pop(0)
            # This step writes the key/value of the last token, at position num_computed.
            while seq.num_computed + 1 > len(seq.block_table) * bs and not self._ensure_free(1):
                victim = queue.pop() if queue else seq
                self._preempt(victim)
                if victim is seq:
                    break
            else:
                if seq.num_computed + 1 > len(seq.block_table) * bs:
                    seq.block_table.append(self.allocator.allocate())
                kept.append(seq)
        self.running = kept
        return Batch("decode", kept) if kept else None

    def step_inputs(self, batch: Batch) -> tuple[list[int], list[int]]:
        """(starts, ends): the token range each sequence feeds to the model this step."""
        ends = [len(s.prompt) + len(s.output) for s in batch.seqs]
        starts = [s.num_computed for s in batch.seqs]
        return starts, ends

    def postprocess(self, batch: Batch, next_tokens: list[int], now: float) -> list[Sequence]:
        """Record each sequence's sampled token; return the sequences that finished."""
        finished = []
        for seq, tok in zip(batch.seqs, next_tokens):
            seq.num_computed = len(seq.prompt) + len(seq.output)
            seq.output.append(tok)
            if seq.first_token_time is None:
                seq.first_token_time = now
            done = len(seq.output) >= seq.max_new_tokens or (not seq.ignore_eos and tok in self.eos_token_ids)
            if done:
                seq.status = Status.FINISHED
                seq.finish_time = now
                finished.append(seq)
            elif batch.kind == "prefill":
                self._cache(seq)  # share the fresh prompt blocks with requests that arrive meanwhile
        for seq in finished:
            self._cache(seq)
            self._release(seq)
        if finished:
            done_ids = {id(s) for s in finished}
            self.running = [s for s in self.running if id(s) not in done_ids]
        return finished
