"""Benchmark drivers, metrics and the paged-gather microbenchmark.

Clients are closed-loop: ``concurrency`` clients each run one job (a trajectory or a single
request) and submit their next request the moment the previous one finishes, with no think time
or tool latency. The same jobs run on every engine, so every engine does the same amount of work.
"""

from __future__ import annotations

import platform
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass

import torch

from .engine import Engine, device_sync
from .traces import Job


@dataclass
class Record:
    arrival: float
    first_token: float
    finish: float
    prompt_len: int
    out_len: int
    cached_tokens: int = 0


class MemTracker:
    """Peak bytes held by tensors on the device (CUDA tracks the peak itself; MPS is sampled)."""

    def __init__(self, device: torch.device):
        self.device, self.peak = device, 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def sample(self) -> None:
        if self.device.type == "mps":
            self.peak = max(self.peak, torch.mps.current_allocated_memory())

    def peak_bytes(self) -> int:
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device)
        self.sample()
        return self.peak


def run_engine(engine: Engine, jobs: list[Job], concurrency: int, mem: MemTracker | None = None) -> list[Record]:
    pending, active, records = deque(jobs), {}, []

    def submit(job: Job, req) -> None:
        prompt, max_new = req
        active[engine.add_request(prompt, max_new, ignore_eos=True).seq_id] = job

    for _ in range(min(concurrency, len(pending))):
        job = pending.popleft()
        submit(job, job.first())
    while engine.has_work():
        finished = engine.step()
        if mem is not None:
            mem.sample()
        for seq in finished:
            if len(seq.output) != seq.max_new_tokens:  # every engine must do the trace's work
                raise RuntimeError(f"request {seq.seq_id} produced {len(seq.output)} of {seq.max_new_tokens} tokens")
            records.append(
                Record(seq.arrival, seq.first_token_time, seq.finish_time, len(seq.prompt), len(seq.output), seq.num_cached_tokens)
            )
            job = active.pop(seq.seq_id)
            nxt = job.next(seq.output)
            if nxt is not None:
                submit(job, nxt)
            elif pending:
                job = pending.popleft()
                submit(job, job.first())
    return records


def run_hf(runner, jobs: list[Job], concurrency: int) -> tuple[list[Record], int]:
    """Static batching: ``concurrency`` jobs advance in lockstep, one batched ``generate`` per step.

    Returns the records and the peak KV-cache size the padded batches needed, in tokens.
    """
    pending, records, peak_kv_tokens = deque(jobs), [], 0
    while pending:
        group = [pending.popleft() for _ in range(min(concurrency, len(pending)))]
        reqs = [(job, job.first()) for job in group]
        while reqs:
            prompts = [r[1][0] for r in reqs]
            max_new = [r[1][1] for r in reqs]
            t0 = time.perf_counter()
            outs, times = runner.generate_batch(prompts, max_new)
            peak_kv_tokens = max(peak_kv_tokens, len(prompts) * (max(map(len, prompts)) + max(max_new)))
            nxt = []
            for (job, (prompt, m)), out in zip(reqs, outs):
                if len(out) != m:
                    raise RuntimeError(f"HF produced {len(out)} of {m} tokens")
                records.append(Record(t0, times[0], times[m - 1], len(prompt), m))
                r = job.next(out)
                if r is not None:
                    nxt.append((job, r))
            reqs = nxt
    return records, peak_kv_tokens


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(records: list[Record], wall: float) -> dict:
    ttft = [r.first_token - r.arrival for r in records]
    tpot = [(r.finish - r.first_token) / (r.out_len - 1) for r in records if r.out_len > 1]
    out_tokens = sum(r.out_len for r in records)
    prompt_tokens = sum(r.prompt_len for r in records)
    return {
        "requests": len(records),
        "wall_s": wall,
        "output_tokens": out_tokens,
        "prompt_tokens": prompt_tokens,
        "output_tok_s": out_tokens / wall,
        "total_tok_s": (out_tokens + prompt_tokens) / wall,
        "req_s": len(records) / wall,
        "ttft_p50_ms": 1000 * _pct(ttft, 0.5),
        "ttft_p95_ms": 1000 * _pct(ttft, 0.95),
        "tpot_mean_ms": 1000 * statistics.fmean(tpot) if tpot else float("nan"),
        "tpot_p50_ms": 1000 * _pct(tpot, 0.5),
        "tpot_p95_ms": 1000 * _pct(tpot, 0.95),
    }


def hardware_info(device: torch.device) -> dict:
    info = {"device": device.type, "torch": torch.__version__, "python": platform.python_version(), "machine": platform.machine()}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        try:
            import subprocess

            info["chip"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    return info


# -- paged-gather microbenchmark ------------------------------------------------------------------


def _time(fn, device: torch.device, iters: int) -> float:
    for _ in range(3):
        fn()
    device_sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    device_sync(device)
    return (time.perf_counter() - t0) / iters


def gather_microbench(
    batch_sizes: list[int],
    ctx_lens: list[int],
    device: torch.device,
    dtype: torch.dtype,
    kv_heads: int = 2,
    q_heads: int = 14,
    head_dim: int = 64,
    block_size: int = 16,
    iters: int = 50,
) -> list[dict]:
    """One layer's decode attention, with keys/values gathered through block tables (paged: whole
    blocks by ``index_select``, as the engine does; paged_naive: per-token advanced indexing) versus
    read from a contiguous per-sequence buffer. Shapes default to Qwen2.5-0.5B's attention."""
    import torch.nn.functional as F

    rows = []
    g = q_heads // kv_heads
    for b in batch_sizes:
        for n in ctx_lens:
            blocks_per_seq = -(-n // block_size)
            num_blocks = b * blocks_per_seq
            k_pool = torch.randn(num_blocks * block_size, kv_heads, head_dim, device=device, dtype=dtype)
            v_pool = torch.randn_like(k_pool)
            # Scatter each sequence's blocks across the pool, as a long-running allocator would.
            perm = torch.randperm(num_blocks).view(b, blocks_per_seq).to(device)
            slots = (perm[:, :, None] * block_size + torch.arange(block_size, device=device)).reshape(b, -1)[:, :n]
            q = torch.randn(b, kv_heads, g, head_dim, device=device, dtype=dtype)
            mask = torch.ones(b, 1, 1, n, dtype=torch.bool, device=device)
            k_contig = torch.randn(b, kv_heads, n, head_dim, device=device, dtype=dtype)
            v_contig = torch.randn_like(k_contig)

            blocks = perm.flatten()
            kb, vb = k_pool.view(num_blocks, block_size, kv_heads, head_dim), v_pool.view(num_blocks, block_size, kv_heads, head_dim)

            def paged(q=q, kb=kb, vb=vb, blocks=blocks, mask=mask, b=b, n=n):  # what the engine does
                k = kb.index_select(0, blocks).view(b, -1, kv_heads, head_dim)[:, :n].transpose(1, 2)
                v = vb.index_select(0, blocks).view(b, -1, kv_heads, head_dim)[:, :n].transpose(1, 2)
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

            def paged_naive(q=q, k_pool=k_pool, v_pool=v_pool, slots=slots, mask=mask):  # per-token advanced indexing
                k = k_pool[slots].transpose(1, 2)
                v = v_pool[slots].transpose(1, 2)
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

            def contiguous(q=q, k=k_contig, v=v_contig, mask=mask):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

            def gather_only(kb=kb, vb=vb, blocks=blocks):
                return kb.index_select(0, blocks), vb.index_select(0, blocks)

            fns = (paged, paged_naive, contiguous, gather_only)
            t_paged, t_naive, t_contig, t_gather = (_time(f, device, iters) for f in fns)
            rows.append(
                {
                    "batch": b,
                    "ctx": n,
                    "paged_us": 1e6 * t_paged,
                    "paged_naive_us": 1e6 * t_naive,
                    "contiguous_us": 1e6 * t_contig,
                    "gather_us": 1e6 * t_gather,
                    "paged_over_contiguous": t_paged / t_contig,
                }
            )
    return rows


def as_dict(obj) -> dict:
    return asdict(obj)
