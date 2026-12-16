"""Command line: ``loopserve generate``, ``loopserve parity``, ``loopserve bench {run,gather,report}``."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import __version__

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def _device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


def _commit() -> str | None:
    """The source revision results were produced with (set by the Kaggle kernel, else read from git)."""
    if os.environ.get("LOOPSERVE_COMMIT"):
        return os.environ["LOOPSERVE_COMMIT"]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent, timeout=5
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _model_revision(path: Path) -> str | None:
    """The Hub commit of a cached checkpoint (its snapshot folder name), or None for a local folder."""
    return path.name if path.parent.name == "snapshots" else None


def _transformers_version() -> str | None:
    try:
        import transformers

        return transformers.__version__
    except ImportError:
        return None


def _free(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _chat_ids(tok, text: str) -> list[int]:
    """Token ids of one user turn under the tokenizer's chat template.

    transformers 4.x returns a list of ids; 5.x returns a BatchEncoding (a Mapping, not a dict), and
    ``list()`` of that is its keys. Ask for a dict explicitly and accept either shape.
    """
    out = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True, return_dict=True)
    ids = out["input_ids"] if isinstance(out, Mapping) else out
    if ids and isinstance(ids[0], list):  # batched shape [[...]]
        ids = ids[0]
    return [int(t) for t in ids]


def cmd_generate(a) -> int:
    from transformers import AutoTokenizer

    from .engine import Engine
    from .model import load_model, resolve_model_path

    device, dtype = _device(a.device), DTYPES[a.dtype]
    path = resolve_model_path(a.model)
    tok = AutoTokenizer.from_pretrained(path)
    model = load_model(str(path), dtype, device)
    engine = Engine.with_kv_budget(model, int(a.kv_gb * 2**30))
    prompts = [_chat_ids(tok, p) for p in a.prompt]
    for p, out in zip(a.prompt, engine.generate(prompts, a.max_new)):
        print(f"> {p}\n{tok.decode(out, skip_special_tokens=True)}\n")
    return 0


def cmd_parity(a) -> int:
    """Greedy outputs of the hand-written model versus Hugging Face ``generate``, token by token."""
    from transformers import AutoTokenizer

    from .engine import Engine
    from .hf_baseline import HFRunner
    from .model import load_model, resolve_model_path

    device, dtype = _device(a.device), DTYPES[a.dtype]
    path = resolve_model_path(a.model)
    tok = AutoTokenizer.from_pretrained(path)
    texts = [
        "The capital of France is",
        "def fibonacci(n):",
        "Explain paged attention in one sentence:",
        "List three prime numbers:",
        "In 1969, the first humans",
        "SELECT name FROM users WHERE",
    ][: a.prompts]
    prompts = [tok(t).input_ids for t in texts]
    hf = HFRunner(str(path), device, dtype)
    refs = [hf.generate_batch([p], [a.max_new])[0][0] for p in prompts]  # one at a time: no padding
    del hf
    _free(device)
    engine = Engine(load_model(str(path), dtype, device), num_blocks=512, block_size=a.block_size)
    outs = engine.generate(prompts, a.max_new, ignore_eos=True)  # all at once: batched and paged
    ok = 0
    for t, o, r in zip(texts, outs, refs):
        same = o == r
        ok += same
        first = next((i for i, (x, y) in enumerate(zip(o, r)) if x != y), None)
        print(f"{'MATCH' if same else f'DIFF at token {first}':>16}  {t!r} -> {tok.decode(o)!r}")
    print(f"{ok}/{len(texts)} prompts token-identical over {a.max_new} tokens ({device.type}, {a.dtype})")
    return 0 if ok == len(texts) else 1


def _specs(a):
    from .traces import AgentSpec, ShareGPTSpec

    agent = AgentSpec(trajectories=a.trajectories, steps=a.steps, system_len=a.system_len, seed=a.seed)
    sharegpt = ShareGPTSpec(requests=a.requests, seed=a.seed)
    return agent, sharegpt


def cmd_bench_run(a) -> int:
    from .bench import MemTracker, hardware_info, run_engine, run_hf, summarize
    from .config import ModelConfig
    from .engine import Engine
    from .hf_baseline import HFRunner
    from .model import load_model, resolve_model_path
    from .traces import make_jobs

    device, dtype = _device(a.device), DTYPES[a.dtype]
    path = resolve_model_path(a.model)
    agent, sharegpt = _specs(a)
    spec = asdict(agent) if a.workload == "agent" else asdict(sharegpt)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "meta": {
            "loopserve": __version__,
            "commit": _commit(),
            "model": a.model,
            "dtype": a.dtype,
            "workload": a.workload,
            "spec": spec,
            "kv_gb": a.kv_gb,
            "block_size": a.block_size,
            "max_prefill_tokens": a.max_prefill_tokens,
            "model_revision": _model_revision(path),
            "transformers": _transformers_version(),
            "hardware": hardware_info(device),
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "argv": a.argv,
            "repeats": a.repeats,
            "warmup_jobs": a.warmup_jobs,
            "generation": {"loopserve": {"decoding": "greedy (argmax)", "ignore_eos": True}},
        },
        "runs": [],
    }
    if out.exists() and a.append:  # keep the first run's metadata and note what was added to it
        old = json.loads(out.read_text())
        added = {k: doc["meta"][k] for k in ("commit", "started", "argv", "kv_gb", "repeats", "warmup_jobs")}
        doc = {"meta": old["meta"], "runs": old["runs"]}
        doc["meta"].setdefault("appended", []).append(added)

    def save():
        out.write_text(json.dumps(doc, indent=1))

    cfg = ModelConfig.from_pretrained(path)
    kv_bytes_per_token = cfg.kv_bytes_per_token(torch.finfo(dtype).bits // 8)

    def jobs(limit=None):
        js = make_jobs(a.workload, agent, sharegpt)
        return js[:limit] if limit else js

    def per_request(records, t0):  # one row per request: [arrival s, TTFT s, finish s, prompt len, output len, cached]
        return [
            [
                round(r.arrival - t0, 6),
                round(r.first_token - r.arrival, 6),
                round(r.finish - t0, 6),
                r.prompt_len,
                r.out_len,
                r.cached_tokens,
            ]
            for r in records
        ]

    def run_hf_once(runner, c, job_list):
        mem = MemTracker(device)
        runner.on_step = mem.sample
        t0 = time.perf_counter()
        records, kv_tokens = run_hf(runner, job_list, c)
        wall = time.perf_counter() - t0
        return summarize(records, wall) | {
            "peak_mem_bytes": mem.peak_bytes(),
            "kv_peak_bytes": kv_tokens * kv_bytes_per_token,  # calculated from the padded batch shapes
            "per_request": per_request(records, t0),
        }

    def run_engine_once(model, c, prefix_cache, job_list):
        engine = Engine.with_kv_budget(
            model,
            int(a.kv_gb * 2**30),
            a.block_size,
            max_num_seqs=c,
            max_prefill_tokens=a.max_prefill_tokens,
            prefix_cache=prefix_cache,
        )
        engine.generate([[1000 + i for i in range(64)]] * 2, 8, ignore_eos=True)  # warm-up
        engine.stats = type(engine.stats)()
        engine.scheduler.num_preemptions = 0
        if engine.radix is not None:  # start cold: drop the warm-up's cached blocks
            engine.radix.evict(engine.allocator.num_blocks)
            engine.radix.num_evicted = 0
        mem = MemTracker(device)
        t0 = time.perf_counter()
        records = run_engine(engine, job_list, c, mem)
        wall = time.perf_counter() - t0
        st = engine.stats
        return summarize(records, wall) | {
            "peak_mem_bytes": mem.peak_bytes(),
            "kv_pool_bytes": engine.cache.nbytes,
            "kv_peak_bytes": st.peak_blocks_used * a.block_size * kv_bytes_per_token,
            "prefill_steps": st.prefill_steps,
            "decode_steps": st.decode_steps,
            "prefill_time_s": st.prefill_time,
            "decode_time_s": st.decode_time,
            "cached_prompt_tokens": st.cached_tokens,
            "computed_prompt_tokens": st.computed_tokens,
            "mean_decode_batch": (sum(st.decode_batch_sizes) / len(st.decode_batch_sizes)) if st.decode_batch_sizes else 0,
            "preemptions": engine.scheduler.num_preemptions,
            "kv_gb": a.kv_gb,
            "kv_pool_blocks": engine.allocator.num_blocks,
            "admitted_tokens": st.prompt_tokens,  # prompts, plus outputs recomputed after a preemption
            "evicted_blocks": engine.radix.num_evicted if engine.radix is not None else 0,
            "per_request": per_request(records, t0),
        }

    def load(name):
        if name == "hf":
            runner = HFRunner(str(path), device, dtype)
            doc["meta"]["generation"]["hf"] = runner.generation_settings()
            doc["meta"]["generation"]["hf_checkpoint_defaults_dropped"] = runner.checkpoint_generation_config
            runner.generate_batch([[1000 + i for i in range(64)]] * 2, [8, 8])  # warm-up
            return runner
        if name in ("loopserve", "loopserve-noprefix"):
            return load_model(str(path), dtype, device)
        raise SystemExit(f"unknown engine {name!r}")

    def run_once(name, target, c, job_list):
        if name == "hf":
            return run_hf_once(target, c, job_list)
        return run_engine_once(target, c, prefix_cache=(name == "loopserve"), job_list=job_list)

    concurrency = _ints(a.concurrency)
    for rep in range(a.repeats):  # repeats interleave engines, so drift over the session hits all of them
        for name in a.engines.split(","):
            target = load(name)
            if a.warmup_jobs:  # a throwaway configuration before the first measured one
                _free(device)
                t0 = time.perf_counter()
                run_once(name, target, max(concurrency), jobs(a.warmup_jobs))
                print(
                    f"{name:>20} warm-up: {a.warmup_jobs} jobs at c={max(concurrency)} in {time.perf_counter() - t0:.1f} s", flush=True
                )
            for c in concurrency:
                _free(device)
                try:
                    stats = run_once(name, target, c, jobs())
                except RuntimeError as e:  # recorded, not hidden: a static batch can outgrow the device
                    msg = str(e)
                    if "out of memory" in msg.lower():
                        kind = "out of memory"
                    elif "ImpactingInteractivity" in msg:  # macOS aborts GPU work that runs too long in one go
                        kind = "aborted by the macOS GPU watchdog"
                    else:
                        raise
                    doc["runs"].append({"engine": name, "concurrency": c, "repeat": rep, "error": f"{kind}: {msg[:200]}"})
                    save()
                    print(f"{name:>20} c={c:<3} {kind}", flush=True)
                    if device.type == "mps":
                        break  # this engine's larger batches would run even longer steps; go to the next engine
                    continue
                row = {"engine": name, "concurrency": c, "repeat": rep, **stats}
                doc["runs"].append(row)
                save()
                extra = f"  preempt {row['preemptions']}  evicted {row['evicted_blocks']}" if "preemptions" in row else ""
                print(
                    f"{name:>20} c={c:<3} r{rep} {row['output_tok_s']:8.1f} out tok/s  {row['req_s']:6.2f} req/s  "
                    f"TTFT p50 {row['ttft_p50_ms']:8.1f} ms  p95 {row['ttft_p95_ms']:8.1f} ms  "
                    f"TPOT {row['tpot_mean_ms']:6.1f} ms{extra}",
                    flush=True,
                )
            del target
            _free(device)
    return 0


def cmd_bench_gather(a) -> int:
    from .bench import gather_microbench, hardware_info

    device, dtype = _device(a.device), DTYPES[a.dtype]
    rows = gather_microbench(_ints(a.batch), _ints(a.ctx), device, dtype, iters=a.iters)
    for r in rows:
        print(
            f"B={r['batch']:<4} ctx={r['ctx']:<6} paged {r['paged_us']:9.1f} us  naive {r['paged_naive_us']:9.1f} us  "
            f"contiguous {r['contiguous_us']:9.1f} us  "
            f"gather {r['gather_us']:9.1f} us  ratio {r['paged_over_contiguous']:.2f}"
        )
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "dtype": a.dtype,
            "hardware": hardware_info(device),
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        Path(a.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    return 0


def _hw_label(hw: dict) -> str:
    if hw["device"] == "mps":
        return f"{hw.get('chip', 'Apple silicon')} (MPS)"
    return hw.get("gpu", hw["device"])


def _t(x: float, fmt: str) -> str:
    """Format a number truncated toward zero to the precision of ``fmt`` (e.g. ".1f", ",.0f"), never rounded up."""
    digits = int(fmt.rstrip("f").split(".")[-1] or 0)
    scale = 10**digits
    return format(math.trunc(x * scale + (1e-9 if x >= 0 else -1e-9)) / scale, fmt)


def _spread(xs: list[float], fmt: str) -> str:
    """One value, or the mean with the min-max range when a configuration ran more than once."""
    if len(xs) == 1:
        return _t(xs[0], fmt)
    return f"{_t(sum(xs) / len(xs), fmt)} ({_t(min(xs), fmt)}-{_t(max(xs), fmt)})"


def group_runs(runs: list[dict]) -> dict[tuple, list[dict]]:
    """Runs grouped by (engine, KV pool size, concurrency), in first-seen order; errors are kept apart."""
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        key = (r["engine"], r.get("kv_gb"), r["concurrency"], "error" in r)
        groups.setdefault(key, []).append(r)
    return groups


def report_markdown(doc: dict) -> str:
    m = doc["meta"]
    hw = m["hardware"]
    groups = group_runs(doc["runs"])
    kv_sizes = {k[1] for k in groups if k[1] is not None}
    show_kv = len(kv_sizes) > 1
    repeated = any(len(rs) > 1 for rs in groups.values())
    lines = [f"**{m['workload']}** on {_hw_label(hw)}, {m['model']} {m['dtype']}"]
    lines.append("\nNumbers are truncated to the precision shown, not rounded.")
    if repeated:
        lines.append("Repeated configurations show the mean and, in brackets, the min-max over runs.")
    kv_col = " KV GiB |" if show_kv else ""
    lines += [
        "",
        f"| engine |{kv_col} conc. | runs | out tok/s | req/s | TTFT p50 ms | TTFT p95 ms | TPOT mean ms | prompt tokens computed "
        "| preempt. | peak mem GiB |",
        "|---|" + ("---:|" if show_kv else "") + "---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (engine, kv, c, err), rs in groups.items():
        kv_cell = f" {kv if kv is not None else ''} |" if show_kv else ""
        if err:
            lines.append(f"| {engine} |{kv_cell} {c} | {len(rs)} | {rs[0]['error'].split(':')[0]} | | | | | | | |")
            continue

        def col(k, fmt, rs=rs):
            return _spread([r[k] for r in rs], fmt)

        computed = sorted({r.get("computed_prompt_tokens", r["prompt_tokens"]) for r in rs})
        comp = f"{computed[0]:,}" if len(computed) == 1 else f"{computed[0]:,}-{computed[-1]:,}"
        pre = col("preemptions", ".0f") if "preemptions" in rs[0] else ""
        lines.append(
            f"| {engine} |{kv_cell} {c} | {len(rs)} | {col('output_tok_s', '.1f')} | {col('req_s', '.2f')} | "
            f"{col('ttft_p50_ms', '.0f')} | {col('ttft_p95_ms', '.0f')} | {col('tpot_mean_ms', '.1f')} | "
            f"{comp} / {rs[0]['prompt_tokens']:,} | {pre} | {_t(max(r['peak_mem_bytes'] for r in rs) / 2**30, '.2f')} |"
        )
    return "\n".join(lines)


def cmd_bench_report(a) -> int:
    for f in a.files:
        doc = json.loads(Path(f).read_text())
        if "rows" in doc:
            hw = doc["meta"]["hardware"]
            print(f"**paged gather vs contiguous**, one decode attention layer, {_hw_label(hw)} {doc['meta']['dtype']}\n")
            print(
                "| batch | ctx | paged (index_select) us | paged (advanced indexing) us | contiguous us "
                "| gather only us | paged / contiguous |"
            )
            print("|---:|---:|---:|---:|---:|---:|---:|")
            for r in doc["rows"]:
                naive = _t(r["paged_naive_us"], ".0f") if "paged_naive_us" in r else ""
                print(
                    f"| {r['batch']} | {r['ctx']} | {_t(r['paged_us'], '.0f')} | {naive} | "
                    f"{_t(r['contiguous_us'], '.0f')} | {_t(r['gather_us'], '.0f')} | {_t(r['paged_over_contiguous'], '.2f')} |"
                )
        else:
            print(report_markdown(doc))
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="loopserve", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, dtype="float16"):
        sp.add_argument("--model", default=DEFAULT_MODEL)
        sp.add_argument("--device", default="auto")
        sp.add_argument("--dtype", default=dtype, choices=DTYPES)

    g = sub.add_parser("generate", help="greedy-generate replies to chat prompts")
    common(g)
    g.add_argument("prompt", nargs="+")
    g.add_argument("--max-new", type=int, default=128)
    g.add_argument("--kv-gb", type=float, default=0.5)
    g.set_defaults(fn=cmd_generate)

    pa = sub.add_parser("parity", help="compare greedy outputs with Hugging Face generate")
    common(pa, dtype="float32")
    pa.add_argument("--prompts", type=int, default=6)
    pa.add_argument("--max-new", type=int, default=32)
    pa.add_argument("--block-size", type=int, default=16)
    pa.set_defaults(fn=cmd_parity)

    b = sub.add_parser("bench", help="benchmarks").add_subparsers(dest="bench_cmd", required=True)
    r = b.add_parser("run", help="run a workload on one or more engines at several concurrency levels")
    common(r)
    r.add_argument("--workload", choices=["agent", "sharegpt"], required=True)
    r.add_argument("--engines", default="loopserve,loopserve-noprefix,hf")
    r.add_argument("--concurrency", default="1,2,4,8")
    r.add_argument("--kv-gb", type=float, default=1.0, help="KV pool size for loopserve")
    r.add_argument("--block-size", type=int, default=16)
    r.add_argument("--max-prefill-tokens", type=int, default=4096)
    r.add_argument("--trajectories", type=int, default=16)
    r.add_argument("--steps", type=int, default=6)
    r.add_argument("--system-len", type=int, default=1024)
    r.add_argument("--requests", type=int, default=64)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    r.add_argument("--append", action="store_true", help="keep runs already in --out")
    r.add_argument("--repeats", type=int, default=1, help="run every engine and concurrency this many times")
    r.add_argument("--warmup-jobs", type=int, default=0, help="before measuring an engine, run this many jobs and discard them")
    r.set_defaults(fn=cmd_bench_run)

    ga = b.add_parser("gather", help="paged-gather vs contiguous decode attention, one layer")
    common(ga)
    ga.add_argument("--batch", default="1,4,16,64")
    ga.add_argument("--ctx", default="256,1024,4096")
    ga.add_argument("--iters", type=int, default=50)
    ga.add_argument("--out")
    ga.set_defaults(fn=cmd_bench_gather)

    rep = b.add_parser("report", help="print result files as markdown tables")
    rep.add_argument("files", nargs="+")
    rep.set_defaults(fn=cmd_bench_report)

    a = p.parse_args(argv)
    a.argv = list(sys.argv[1:] if argv is None else argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
