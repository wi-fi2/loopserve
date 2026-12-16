"""Run the same closed-loop traces on vLLM, as an industrial reference point (not part of loopserve).

    pip install vllm && pip install --no-deps -e .
    python scripts/vllm_bench.py --workload agent --trajectories 32 --steps 8 --concurrency 1,8,32 --out results/vllm-agent.json

The driver is the one ``loopserve bench run`` uses: ``c`` clients, each submitting its next request
the moment the previous one returns. Requests are greedy (temperature 0), ignore EOS and must
produce exactly the trace's output length, so vLLM does the same work as the other engines. vLLM
runs with its defaults (CUDA graphs, chunked prefill, its own attention backend) plus prefix
caching; the prefix cache is reset before every configuration. If vLLM fails to start or run, the
error is written to the result file instead.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import traceback
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from loopserve.bench import Record, summarize
from loopserve.traces import AgentSpec, ShareGPTSpec, make_jobs


def run_vllm(engine, jobs, concurrency: int, sampling_cls) -> list[Record]:
    pending, active, records, ids = deque(jobs), {}, [], iter(range(10**9))

    def submit(job, req):
        prompt, max_new = req
        rid = str(next(ids))
        params = sampling_cls(temperature=0.0, max_tokens=max_new, min_tokens=max_new, ignore_eos=True)
        active[rid] = {"job": job, "arrival": time.perf_counter(), "first": None, "prompt_len": len(prompt), "max_new": max_new}
        engine.add_request(rid, {"prompt_token_ids": prompt}, params)

    for _ in range(min(concurrency, len(pending))):
        job = pending.popleft()
        submit(job, job.first())
    while engine.has_unfinished_requests():
        outs = engine.step()
        now = time.perf_counter()
        for o in outs:
            st = active[o.request_id]
            toks = list(o.outputs[0].token_ids)
            if st["first"] is None and toks:
                st["first"] = now
            if not o.finished:
                continue
            del active[o.request_id]
            if len(toks) != st["max_new"]:
                raise RuntimeError(f"vLLM produced {len(toks)} of {st['max_new']} tokens")
            cached = getattr(o, "num_cached_tokens", None) or 0
            records.append(Record(st["arrival"], st["first"], now, st["prompt_len"], len(toks), cached))
            job = st["job"]
            nxt = job.next(toks)
            if nxt is not None:
                submit(job, nxt)
            elif pending:
                job = pending.popleft()
                submit(job, job.first())
    return records


def _commit() -> str | None:
    if os.environ.get("LOOPSERVE_COMMIT"):  # set by the Kaggle kernel
        return os.environ["LOOPSERVE_COMMIT"]
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent)
        return out.stdout.strip() or None
    except OSError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--workload", choices=["agent", "sharegpt"], required=True)
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--trajectories", type=int, default=32)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    agent = AgentSpec(trajectories=a.trajectories, steps=a.steps, seed=a.seed)
    sharegpt = ShareGPTSpec(requests=a.requests, seed=a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "meta": {
            "engine": "vllm",
            "model": a.model,
            "dtype": "float16",
            "workload": a.workload,
            "spec": asdict(agent) if a.workload == "agent" else asdict(sharegpt),
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "commit": _commit(),
            "generation": {"vllm": {"temperature": 0.0, "ignore_eos": True, "min_tokens = max_tokens": True}},
        },
        "runs": [],
    }

    def save():
        out.write_text(json.dumps(doc, indent=1))

    try:
        import torch
        import vllm
        from vllm import EngineArgs, LLMEngine, SamplingParams

        doc["meta"]["vllm"] = vllm.__version__
        doc["meta"]["hardware"] = {"device": "cuda", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
        args = dict(
            model=a.model,
            dtype="float16",
            enable_prefix_caching=True,
            gpu_memory_utilization=a.gpu_memory_utilization,
            max_model_len=a.max_model_len,
            seed=0,
        )
        doc["meta"]["engine_args"] = args
        t0 = time.perf_counter()
        engine = LLMEngine.from_engine_args(EngineArgs(**args))
        doc["meta"]["startup_s"] = time.perf_counter() - t0
        save()
        run_vllm(engine, make_jobs(a.workload, agent, sharegpt)[:4], 4, SamplingParams)  # warm-up, discarded
        for c in (int(x) for x in a.concurrency.split(",") if x):
            engine.reset_prefix_cache()
            t0 = time.perf_counter()
            records = run_vllm(engine, make_jobs(a.workload, agent, sharegpt), c, SamplingParams)
            wall = time.perf_counter() - t0
            row = {"engine": "vllm", "concurrency": c, "repeat": 0, **summarize(records, wall)}
            row["cached_prompt_tokens"] = sum(r.cached_tokens for r in records)
            row["computed_prompt_tokens"] = row["prompt_tokens"] - row["cached_prompt_tokens"]
            # Not measured: vLLM's engine core runs in another process, so this process's allocator sees
            # none of its memory (the first run recorded 0 here). vLLM logs its KV cache size at startup.
            row["peak_mem_bytes"] = None
            row["per_request"] = [  # [arrival s, TTFT s, finish s, prompt len, output len, cached], as bench run
                [round(r.arrival - t0, 6), round(r.first_token - r.arrival, 6), round(r.finish - t0, 6), r.prompt_len, r.out_len]
                + [r.cached_tokens]
                for r in records
            ]
            doc["runs"].append(row)
            save()
            print(
                f"vllm c={c:<3} {row['output_tok_s']:8.1f} out tok/s  {row['req_s']:6.2f} req/s  "
                f"TTFT p50 {row['ttft_p50_ms']:8.1f} ms  "
                f"p95 {row['ttft_p95_ms']:8.1f} ms  TPOT {row['tpot_mean_ms']:6.1f} ms  cached {row['cached_prompt_tokens']:,}",
                flush=True,
            )
    except Exception as e:  # recorded, not hidden
        doc["error"] = f"{type(e).__name__}: {e}"[:2000]
        doc["traceback"] = traceback.format_exc()[-6000:]
        save()
        print(doc["traceback"], flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
