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


def _write_tiny_tokenizer(path):
    """A word-level tokenizer with a chat template, built offline, so `generate` runs without a download."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "<s>", "</s>", "<unk>", "<|im_start|>", "<|im_end|>", "user", "assistant", "\n"]
    words += [f"w{i}" for i in range(200)] + ["What", "is", "a", "KV", "cache?"]
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="</s>")
    fast.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
    )
    fast.save_pretrained(path)


def test_generate_prints_a_reply(tiny_checkpoint, capsys):
    _write_tiny_tokenizer(tiny_checkpoint)
    args = ["generate", "What is a KV cache?", "--model", str(tiny_checkpoint), "--device", "cpu", "--dtype", "float32"]
    assert main(args + ["--max-new", "5", "--kv-gb", "0.01"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("> What is a KV cache?\n") and len(out.splitlines()) >= 2


def test_chat_ids_accepts_list_and_mapping():
    from transformers import BatchEncoding

    from loopserve.cli import _chat_ids

    class Tok:
        def __init__(self, ret):
            self.ret = ret

        def apply_chat_template(self, *a, **kw):
            return self.ret

    assert _chat_ids(Tok([5, 6, 7]), "x") == [5, 6, 7]
    assert _chat_ids(Tok(BatchEncoding({"input_ids": [5, 6], "attention_mask": [1, 1]})), "x") == [5, 6]
    assert _chat_ids(Tok({"input_ids": [[5, 6]]}), "x") == [5, 6]


def test_bench_run_repeats_warmup_and_memory_pressure(tiny_checkpoint, tmp_path, capsys):
    out = tmp_path / "kv.json"
    args = ["bench", "run", "--workload", "agent", "--model", str(tiny_checkpoint), "--device", "cpu", "--dtype", "float32"]
    args += ["--trajectories", "4", "--steps", "2", "--system-len", "48", "--concurrency", "4", "--out", str(out)]
    # a pool too small to keep the four trajectories' prefixes, then one that keeps them all
    assert main(args + ["--engines", "loopserve,hf", "--repeats", "2", "--warmup-jobs", "1", "--kv-gb", "0.0005"]) == 0
    assert main(args + ["--engines", "loopserve", "--kv-gb", "0.01", "--append"]) == 0
    doc = json.loads(out.read_text())
    assert doc["meta"]["generation"]["hf"]["eos_token_id"] is None
    assert doc["meta"]["generation"]["loopserve"]["ignore_eos"] is True
    runs = [r for r in doc["runs"] if r["engine"] == "loopserve"]
    assert [(r["kv_gb"], r["repeat"]) for r in runs] == [(0.0005, 0), (0.0005, 1), (0.01, 0)]
    small, big = runs[0], runs[2]
    assert small["evicted_blocks"] > 0 and big["evicted_blocks"] == 0
    for r in doc["runs"]:
        assert len(r["per_request"]) == r["requests"] == 8
        assert sum(x[4] for x in r["per_request"]) == r["output_tokens"]  # output lengths as the trace asks
    assert main(["bench", "report", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| loopserve | 0.0005 | 4 | 2 |" in text and "min-max" in text
