"""Scheduler invariants, driven through the real engine on the tiny random-weight model."""

import random

import pytest
import torch

from loopserve.engine import Engine
from loopserve.scheduler import Status


def _check_invariants(engine):
    sched, alloc = engine.scheduler, engine.allocator
    alloc.check()
    refs = [0] * alloc.num_blocks
    for seq in sched.running:
        assert seq.status is Status.RUNNING
        assert len(seq.block_table) == len(set(seq.block_table))
        assert len(seq.block_table) * engine.block_size >= seq.num_computed
        for b in seq.block_table:
            refs[b] += 1
    if engine.radix is not None:
        for b in engine.radix.cached_blocks():
            refs[b] += 1
    assert refs == alloc.ref  # every reference is accounted for
    for seq in sched.waiting:
        assert seq.status is Status.WAITING and not seq.block_table
    assert len(sched.running) <= sched.max_num_seqs


def _drive(engine, check=True):
    finished = []
    while engine.has_work():
        finished += engine.step()
        if check:
            _check_invariants(engine)
    return finished


@pytest.mark.parametrize("prefix_cache", [True, False])
def test_continuous_batching_matches_one_at_a_time(tiny_model, prefix_cache):
    g = torch.Generator().manual_seed(0)
    shared = torch.randint(3, 500, (24,), generator=g).tolist()
    prompts = [shared + torch.randint(3, 500, (n,), generator=g).tolist() for n in (3, 11, 1, 20, 7, 15)]
    lens = [5, 30, 12, 3, 25, 9]
    ref = [Engine(tiny_model, 64, 4).generate([p], n, ignore_eos=True)[0] for p, n in zip(prompts, lens)]
    engine = Engine(tiny_model, 64, 4, max_num_seqs=3, prefix_cache=prefix_cache)
    seqs = [engine.add_request(p, n) for p, n in zip(prompts, lens)]
    _drive(engine)
    assert [s.output for s in seqs] == ref
    assert engine.allocator.num_used == (engine.radix.num_nodes if prefix_cache else 0)


def test_steps_are_prefill_or_decode_and_new_requests_join_mid_flight(tiny_model):
    engine = Engine(tiny_model, 64, 4, max_num_seqs=8)
    a = engine.add_request(list(range(10, 30)), 20)
    kinds = []
    orig = engine.scheduler.schedule

    def spy():
        batch = orig()
        if batch is not None:
            kinds.append((batch.kind, len(batch.seqs)))
        return batch

    engine.scheduler.schedule = spy
    for _ in range(5):
        engine.step()
    b = engine.add_request(list(range(40, 50)), 5)  # arrives while a is decoding
    _drive(engine)
    assert kinds[0] == ("prefill", 1) and kinds[5] == ("prefill", 1)  # b is prefilled alone
    assert kinds[6] == ("decode", 2)  # then decodes in the same batch as a
    assert b.finish_time < a.finish_time  # and leaves without waiting for a
    assert len(a.output) == 20 and len(b.output) == 5


def test_preemption_under_block_pressure_recomputes_correctly(tiny_model):
    g = torch.Generator().manual_seed(1)
    prompts = [torch.randint(3, 500, (12,), generator=g).tolist() for _ in range(4)]
    ref = [Engine(tiny_model, 64, 4).generate([p], 40, ignore_eos=True)[0] for p in prompts]
    # 4 sequences x 52 tokens = 52 blocks wanted; give them 20.
    for prefix_cache in (True, False):
        engine = Engine(tiny_model, 20, 4, max_num_seqs=4, prefix_cache=prefix_cache)
        seqs = [engine.add_request(p, 40) for p in prompts]
        _drive(engine)
        assert engine.scheduler.num_preemptions > 0
        assert [s.output for s in seqs] == ref


def test_prefix_cache_serves_agent_steps(tiny_model):
    from loopserve.bench import run_engine
    from loopserve.traces import AgentSpec, make_jobs

    spec = AgentSpec(trajectories=4, steps=3, system_len=40, task_len=(4, 8), out_len=(4, 8), tool_len=(4, 12), token_range=(3, 500))
    results = {}
    for pc in (True, False):
        engine = Engine(tiny_model, 256, 4, max_num_seqs=2, prefix_cache=pc)
        recs = run_engine(engine, make_jobs("agent", agent=spec), concurrency=2)
        results[pc] = (engine.stats, recs)
    with_pc, without = results[True][0], results[False][0]
    assert without.cached_tokens == 0
    assert with_pc.computed_tokens < without.computed_tokens / 2
    assert with_pc.prompt_tokens == without.prompt_tokens
    assert len(results[True][1]) == 12


def test_random_workload_keeps_invariants(tiny_model):
    rng = random.Random(0)
    engine = Engine(tiny_model, 40, 4, max_num_seqs=5, max_prefill_tokens=48)
    base = [rng.randrange(3, 500) for _ in range(16)]
    pending = []
    for _ in range(25):
        p = base[: rng.randint(0, 16)] + [rng.randrange(3, 500) for _ in range(rng.randint(1, 20))]
        pending.append((p, rng.randint(1, 15)))
    seqs = []
    while pending or engine.has_work():
        if pending and rng.random() < 0.5:
            seqs.append(engine.add_request(*pending.pop()))
        if engine.has_work():
            engine.step()
            _check_invariants(engine)
    assert all(s.status is Status.FINISHED and len(s.output) == s.max_new_tokens for s in seqs)
    assert engine.allocator.num_used == engine.radix.num_nodes


def test_request_larger_than_the_cache_is_rejected(tiny_model):
    engine = Engine(tiny_model, 4, 4)
    with pytest.raises(ValueError):
        engine.add_request(list(range(10, 20)), 10)  # 20 tokens > 16 slots


def test_attn_batch_rejects_short_block_tables():
    from loopserve.model import make_attn_batch

    with pytest.raises(ValueError):
        make_attn_batch([[0]], [0], [5], 4, torch.device("cpu"))
    with pytest.raises(ValueError):
        make_attn_batch([[0, 1]], [3], [3], 4, torch.device("cpu"))
