from loopserve.bench import Record, _pct, summarize
from loopserve.traces import AgentJob, AgentSpec, ShareGPTSpec, agent_trajectories, make_jobs, sharegpt_requests


def test_traces_are_reproducible_from_the_seed():
    assert agent_trajectories(AgentSpec(seed=7)) == agent_trajectories(AgentSpec(seed=7))
    assert agent_trajectories(AgentSpec(seed=7)) != agent_trajectories(AgentSpec(seed=8))
    assert sharegpt_requests(ShareGPTSpec(seed=1)) == sharegpt_requests(ShareGPTSpec(seed=1))


def test_agent_job_resends_history_plus_output_plus_tool_result():
    spec = AgentSpec(trajectories=2, steps=3, system_len=10, task_len=(2, 2), out_len=(3, 3), tool_len=(4, 4))
    trajs = agent_trajectories(spec)
    assert trajs[0].prefix[:10] == trajs[1].prefix[:10]  # shared system prompt
    job = AgentJob(trajs[0])
    p1, n1 = job.first()
    p2, _ = job.next([7, 8, 9])
    assert p2 == p1 + [7, 8, 9] + trajs[0].tool_results[0]
    p3, _ = job.next([1, 2, 3])
    assert p3[: len(p2)] == p2 and len(p3) == len(p2) + 3 + 4
    assert job.next([4, 5, 6]) is None


def test_sharegpt_lengths_respect_bounds():
    spec = ShareGPTSpec(requests=200)
    for prompt, out in sharegpt_requests(spec):
        assert spec.prompt_range[0] <= len(prompt) <= spec.prompt_range[1]
        assert spec.out_range[0] <= out <= spec.out_range[1]
    assert len(make_jobs("sharegpt", sharegpt=spec)) == 200


def test_summary_metrics():
    recs = [Record(0.0, 0.1, 1.1, 10, 11), Record(0.0, 0.3, 0.3, 5, 1)]
    s = summarize(recs, wall=2.0)
    assert s["output_tokens"] == 12 and s["output_tok_s"] == 6.0 and s["req_s"] == 1.0
    assert abs(s["ttft_p50_ms"] - 200) < 1e-6
    assert abs(s["tpot_mean_ms"] - 100) < 1e-6  # the 1-token request has no TPOT
    assert _pct([1, 2, 3, 4], 0.5) == 2.5
