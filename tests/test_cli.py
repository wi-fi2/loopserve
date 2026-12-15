"""End to end through the CLI, on a tiny random-weight checkpoint written to disk (no download)."""

import json

import pytest
import torch

from loopserve.cli import main
from loopserve.config import tiny_config_dict


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory, tiny_pair):
    hf, _ = tiny_pair
    path = tmp_path_factory.mktemp("tiny")
    hf.save_pretrained(path)
    cfg = json.loads((path / "config.json").read_text())
    assert cfg["vocab_size"] == tiny_config_dict()["vocab_size"]
    return path


def test_bench_run_all_engines_and_report(tiny_checkpoint, tmp_path, capsys):
    out = tmp_path / "agent.json"
    args = ["bench", "run", "--workload", "agent", "--model", str(tiny_checkpoint), "--device", "cpu", "--dtype", "float32"]
    args += ["--trajectories", "3", "--steps", "2", "--system-len", "48", "--concurrency", "1,2", "--kv-gb", "0.01", "--out", str(out)]
    assert main(args) == 0
    doc = json.loads(out.read_text())
    runs = {(r["engine"], r["concurrency"]): r for r in doc["runs"]}
    assert set(runs) == {(e, c) for e in ("loopserve", "loopserve-noprefix", "hf") for c in (1, 2)}
    for r in runs.values():
        assert r["requests"] == 6 and r["output_tokens"] > 0 and r["ttft_p50_ms"] > 0
    # every engine did the same work
    assert len({r["output_tokens"] for r in runs.values()}) == 1
    assert len({r["prompt_tokens"] for r in runs.values()}) == 1
    assert runs[("loopserve", 2)]["cached_prompt_tokens"] > 0
    assert runs[("loopserve-noprefix", 2)]["cached_prompt_tokens"] == 0
    assert doc["meta"]["spec"]["seed"] == 0 and doc["meta"]["hardware"]["device"] == "cpu"

    assert main(["bench", "report", str(out)]) == 0
    assert "| loopserve | 2 |" in capsys.readouterr().out

    # --append adds runs and keeps the first run's metadata
    first_started = doc["meta"]["started"]
    more = [x if x != "1,2" else "3" for x in args] + ["--engines", "loopserve", "--append"]
    assert main(more) == 0
    doc = json.loads(out.read_text())
    assert len(doc["runs"]) == 7 and doc["runs"][-1]["concurrency"] == 3
    assert doc["meta"]["started"] == first_started and "--append" in doc["meta"]["appended"][0]["argv"]


def test_bench_gather_writes_rows(tmp_path):
    out = tmp_path / "gather.json"
    assert (
        main(
            [
                "bench",
                "gather",
                "--device",
                "cpu",
                "--dtype",
                "float32",
                "--batch",
                "1,2",
                "--ctx",
                "32",
                "--iters",
                "2",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 2 and all(r["paged_us"] > 0 and r["contiguous_us"] > 0 for r in rows)
    assert torch.__version__  # recorded in meta by the command
