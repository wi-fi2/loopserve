"""The hand-written forward pass against Hugging Face, on a random-weight config (no download)."""

import os

import pytest
import torch

from loopserve.engine import Engine
from loopserve.model import KVCache, make_attn_batch

CPU = torch.device("cpu")


def _hf_greedy(hf, prompt, n):
    out = hf.generate(torch.tensor([prompt]), max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0)
    return out[0, len(prompt) :].tolist()


def test_prefill_logits_match_hf(tiny_pair):
    hf, ours = tiny_pair
    seq = torch.randint(3, 500, (50,), generator=torch.Generator().manual_seed(1)).tolist()
    with torch.no_grad():
        ref = hf(torch.tensor([seq])).logits[0]
    cache = KVCache(ours.cfg, 16, 4, torch.float32, CPU)
    batch = make_attn_batch([list(range(13))], [0], [50], 4, CPU)
    batch.last_index = torch.arange(50)  # logits at every position, not only the last
    torch.testing.assert_close(ours(torch.tensor(seq), batch, cache), ref, atol=1e-4, rtol=1e-4)


def test_decode_logits_match_hf_with_scattered_blocks(tiny_pair):
    hf, ours = tiny_pair
    seq = torch.randint(3, 500, (40,), generator=torch.Generator().manual_seed(2)).tolist()
    with torch.no_grad():
        ref = hf(torch.tensor([seq])).logits[0]
    cache = KVCache(ours.cfg, 32, 4, torch.float32, CPU)
    table = [31, 3, 17, 8, 22, 0, 9, 14, 5, 27]  # out of order, as after churn
    logits = ours(torch.tensor(seq[:25]), make_attn_batch([table], [0], [25], 4, CPU), cache)
    torch.testing.assert_close(logits[0], ref[24], atol=1e-4, rtol=1e-4)
    for i in range(25, 40):
        logits = ours(torch.tensor([seq[i]]), make_attn_batch([table], [i], [i + 1], 4, CPU), cache)
        torch.testing.assert_close(logits[0], ref[i], atol=1e-4, rtol=1e-4)


def test_engine_greedy_tokens_identical_to_hf_generate(tiny_pair):
    hf, ours = tiny_pair
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(3, 500, (n,), generator=g).tolist() for n in (7, 33, 18, 64, 1)]
    engine = Engine(ours, num_blocks=128, block_size=4)
    outs = engine.generate(prompts, 24, ignore_eos=True)  # batched, padded, paged
    refs = [_hf_greedy(hf, p, 24) for p in prompts]  # one at a time
    assert outs == refs
    assert len({tuple(o) for o in outs}) == len(outs)  # the outputs are not trivial repeats


def test_prefix_cache_hit_gives_the_same_tokens(tiny_pair):
    hf, ours = tiny_pair
    g = torch.Generator().manual_seed(4)
    shared = torch.randint(3, 500, (40,), generator=g).tolist()
    a = shared + torch.randint(3, 500, (5,), generator=g).tolist()
    b = shared + torch.randint(3, 500, (9,), generator=g).tolist()
    engine = Engine(ours, num_blocks=128, block_size=4)
    out_a = engine.generate([a], 12, ignore_eos=True)[0]
    out_b = engine.generate([b], 12, ignore_eos=True)[0]
    assert engine.stats.cached_tokens == 40  # b's shared 40 tokens came from the cache
    assert [out_a, out_b] == [_hf_greedy(hf, a, 12), _hf_greedy(hf, b, 12)]


def test_engine_stops_at_eos_unless_ignored(tiny_model):
    eos = tiny_model.cfg.eos_token_ids[0]
    engine = Engine(tiny_model, num_blocks=64, block_size=4)
    out = engine.generate([[5, 6, 7]], 50, ignore_eos=True)[0]
    assert len(out) == 50
    engine.scheduler.eos_token_ids = {out[3]}
    out2 = engine.generate([[5, 6, 7]], 50, ignore_eos=False)[0]
    assert out2 == out[: out.index(out[3]) + 1]
    assert eos == 2


@pytest.mark.skipif(not os.environ.get("LOOPSERVE_REAL_MODEL"), reason="set LOOPSERVE_REAL_MODEL=1 to download Qwen2.5-0.5B")
def test_real_model_parity():
    from loopserve.cli import main

    assert main(["parity", "--device", "cpu", "--dtype", "float32", "--prompts", "3", "--max-new", "32"]) == 0
