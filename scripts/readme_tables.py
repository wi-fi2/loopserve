"""Print the README's side-by-side tables from result files (numbers truncated, never rounded up).

python scripts/readme_tables.py results/t4/agent.json results/t4-repeats/agent.json
python scripts/readme_tables.py --kv results/t4-repeats/kv.json
python scripts/readme_tables.py --vllm results/t4-repeats/vllm-agent.json results/t4-repeats/agent.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from loopserve.cli import _spread, _t, group_runs

ENGINES = ("loopserve", "loopserve-noprefix", "hf")


def _col(rs: list[dict], key: str, fmt: str, scale: float = 1.0) -> str:
    return _spread([r[key] * scale for r in rs], fmt) if rs else ""


def side_by_side(doc: dict) -> str:
    groups = group_runs([r for r in doc["runs"] if "error" not in r])
    by = {(e, c): rs for (e, _, c, _), rs in groups.items()}
    concs = sorted({c for (_, c) in by})
    runs = max(len(rs) for rs in by.values())
    lines = [
        f"{runs} run(s) per cell" + ("; mean (min-max)" if runs > 1 else ""),
        "",
        "| clients | loopserve tok/s | cache off tok/s | HF tok/s | loopserve req/s | cache off req/s | HF req/s "
        "| loopserve TTFT p50 / p95 ms | cache off TTFT p50 / p95 ms | HF TTFT p50 / p95 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in concs:
        rs = [by.get((e, c), []) for e in ENGINES]
        tok = [_col(r, "output_tok_s", ".1f") for r in rs]
        req = [_col(r, "req_s", ".2f") for r in rs]
        ttft = [f"{_col(r, 'ttft_p50_ms', ',.0f')} / {_col(r, 'ttft_p95_ms', ',.0f')}" if r else "" for r in rs]
        lines.append(f"| {c} | " + " | ".join(tok + req + ttft) + " |")
    return "\n".join(lines)


def kv_table(doc: dict) -> str:
    lines = [
        "| KV pool | blocks | clients | out tok/s | req/s | TTFT p50 / p95 ms | prompt tokens from cache "
        "| preemptions | blocks evicted |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (_, kv, c, err), rs in group_runs(doc["runs"]).items():
        if err:
            lines.append(f"| {kv} GiB | | {c} | {rs[0]['error'].split(':')[0]} | | | | | |")
            continue
        hit = [100 * r["cached_prompt_tokens"] / r["admitted_tokens"] for r in rs]
        lines.append(
            f"| {kv} GiB | {rs[0]['kv_pool_blocks']:,} | {c} | {_col(rs, 'output_tok_s', '.1f')} | {_col(rs, 'req_s', '.2f')} | "
            f"{_col(rs, 'ttft_p50_ms', ',.0f')} / {_col(rs, 'ttft_p95_ms', ',.0f')} | {_spread(hit, '.1f')}% | "
            f"{_col(rs, 'preemptions', ',.0f')} | {_col(rs, 'evicted_blocks', ',.0f')} |"
        )
    return "\n".join(lines)


def vllm_table(vdoc: dict, ldoc: dict | None) -> str:
    if "error" in vdoc and not vdoc.get("runs"):
        return f"vLLM did not run: {vdoc['error']}"
    ours = {c: rs for (e, _, c, err), rs in group_runs(ldoc["runs"]).items() if e == "loopserve" and not err} if ldoc else {}
    lines = [
        "| clients | vLLM tok/s | vLLM req/s | vLLM TTFT p50 / p95 ms | vLLM TPOT ms | loopserve tok/s | vLLM / loopserve |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in vdoc["runs"]:
        c, mine = r["concurrency"], ours.get(r["concurrency"], [])
        ratio = _t(r["output_tok_s"] / (sum(x["output_tok_s"] for x in mine) / len(mine)), ".2f") + "x" if mine else ""
        lines.append(
            f"| {c} | {_t(r['output_tok_s'], '.1f')} | {_t(r['req_s'], '.2f')} | {_t(r['ttft_p50_ms'], ',.0f')} / "
            f"{_t(r['ttft_p95_ms'], ',.0f')} | {_t(r['tpot_mean_ms'], '.1f')} | {_col(mine, 'output_tok_s', '.1f')} | {ratio} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--kv", action="store_true", help="the KV-pool-size table")
    ap.add_argument("--vllm", action="store_true", help="first file is a vLLM result, second (optional) the loopserve one")
    a = ap.parse_args()
    docs = [json.loads(Path(f).read_text()) for f in a.files]
    if a.vllm:
        print(vllm_table(docs[0], docs[1] if len(docs) > 1 else None))
        return
    for f, doc in zip(a.files, docs):
        print(f"**{f}**\n")
        print(kv_table(doc) if a.kv else side_by_side(doc))
        print()


if __name__ == "__main__":
    main()
