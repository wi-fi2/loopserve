"""Synthetic benchmark workloads, generated from a seed.

Two workloads:

* **Agent traces.** Each trajectory is one agent working on one task. Every trajectory starts with
  the same system prompt (tool descriptions, instructions), then its own task. At each step the
  model writes an action (``out_len`` tokens) and the environment answers with a tool result
  (``tool_len`` tokens); the next step re-sends everything so far. The prompt at step *k* is the
  prompt at step *k-1*, plus the model's own output, plus one tool result, so consecutive steps of
  one trajectory share a long prefix, and all trajectories share the system prompt.
* **ShareGPT-style.** Independent single-turn requests with mixed prompt and output lengths, drawn
  from log-normal distributions. The parameters are chosen to look like chat traffic; they are not
  fitted to the ShareGPT dataset. Nothing is shared between requests.

Token ids are drawn uniformly from a range of ordinary vocabulary ids. The content of a prompt
does not change the cost of running it, and output lengths are fixed by the trace (EOS is ignored),
so the amount of work is the same for every engine.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

TOKEN_LO, TOKEN_HI = 1000, 30000


@dataclass
class AgentTrajectory:
    prefix: list[int]  # system prompt + task
    out_lens: list[int]  # tokens the model writes at each step
    tool_results: list[list[int]]  # tokens appended after each step's output (the last one is unused)


@dataclass
class AgentSpec:
    trajectories: int = 16
    steps: int = 6
    system_len: int = 1024
    task_len: tuple[int, int] = (64, 128)
    out_len: tuple[int, int] = (32, 96)
    tool_len: tuple[int, int] = (64, 256)
    seed: int = 0
    token_range: tuple[int, int] = (TOKEN_LO, TOKEN_HI)


@dataclass
class ShareGPTSpec:
    requests: int = 64
    prompt_median: int = 256
    prompt_sigma: float = 0.9
    prompt_range: tuple[int, int] = (16, 2048)
    out_median: int = 128
    out_sigma: float = 0.8
    out_range: tuple[int, int] = (8, 512)
    seed: int = 0
    token_range: tuple[int, int] = (TOKEN_LO, TOKEN_HI)


def _tokens(rng: random.Random, n: int, token_range: tuple[int, int]) -> list[int]:
    return [rng.randrange(*token_range) for _ in range(n)]


def agent_trajectories(spec: AgentSpec) -> list[AgentTrajectory]:
    rng = random.Random(spec.seed)
    tr = spec.token_range
    system = _tokens(rng, spec.system_len, tr)
    out = []
    for _ in range(spec.trajectories):
        prefix = system + _tokens(rng, rng.randint(*spec.task_len), tr)
        out_lens = [rng.randint(*spec.out_len) for _ in range(spec.steps)]
        tools = [_tokens(rng, rng.randint(*spec.tool_len), tr) for _ in range(spec.steps)]
        out.append(AgentTrajectory(prefix, out_lens, tools))
    return out


def _lognormal_int(rng: random.Random, median: int, sigma: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, round(rng.lognormvariate(0.0, sigma) * median)))


def sharegpt_requests(spec: ShareGPTSpec) -> list[tuple[list[int], int]]:
    rng = random.Random(spec.seed)
    reqs = []
    for _ in range(spec.requests):
        p = _lognormal_int(rng, spec.prompt_median, spec.prompt_sigma, *spec.prompt_range)
        o = _lognormal_int(rng, spec.out_median, spec.out_sigma, *spec.out_range)
        reqs.append((_tokens(rng, p, spec.token_range), o))
    return reqs


# -- jobs: what a benchmark client runs ---------------------------------------------------------


@dataclass
class Job:
    """A client's work: one or more requests, each possibly depending on the previous output."""

    def first(self) -> tuple[list[int], int]:
        raise NotImplementedError

    def next(self, output: list[int]) -> tuple[list[int], int] | None:
        raise NotImplementedError


@dataclass
class AgentJob(Job):
    traj: AgentTrajectory
    step: int = 0
    context: list[int] = field(default_factory=list)

    def first(self):
        self.step, self.context = 0, list(self.traj.prefix)
        return list(self.context), self.traj.out_lens[0]

    def next(self, output):
        self.context += output
        self.step += 1
        if self.step >= len(self.traj.out_lens):
            return None
        self.context += self.traj.tool_results[self.step - 1]
        return list(self.context), self.traj.out_lens[self.step]


@dataclass
class SingleJob(Job):
    prompt: list[int]
    max_new: int

    def first(self):
        return list(self.prompt), self.max_new

    def next(self, output):
        return None


def make_jobs(workload: str, agent: AgentSpec | None = None, sharegpt: ShareGPTSpec | None = None) -> list[Job]:
    if workload == "agent":
        return [AgentJob(t) for t in agent_trajectories(agent or AgentSpec())]
    if workload == "sharegpt":
        return [SingleJob(p, o) for p, o in sharegpt_requests(sharegpt or ShareGPTSpec())]
    raise ValueError(f"unknown workload {workload!r}")
