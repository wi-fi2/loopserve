# loopserve

[Live site](https://wi-fi2.github.io/loopserve/)

**A small LLM inference engine in PyTorch, built and measured for agent loops.** loopserve runs
Qwen2.5-0.5B through a hand-written forward pass over a paged KV cache, schedules requests with
continuous batching, and keeps finished prefixes in a radix tree so the next step of an agent
does not recompute them.

An agent re-sends its whole history on every step: the same system prompt and tool descriptions,
every earlier action and tool result, then one new tool result. Most of each prompt was already
computed one step earlier. This repo measures how much of that work a prefix cache removes on
agent-style traces, what it costs on traffic with nothing to share, and where block-table
indirection costs more than it saves.

```mermaid
flowchart LR
    C([Agent clients]) -->|prompt = history + tool result| S
    subgraph Engine
        S[Scheduler<br/>prefill step or decode step] -->|match prefix| R[(Radix tree<br/>token blocks, LRU)]
        S -->|allocate / free| A[Block allocator<br/>ref-counted]
        R -.->|holds refs| A
        S --> M[Qwen2 forward<br/>write K/V to slots<br/>gather by block table<br/>SDPA]
        M <--> KV[(Paged KV pool)]
    end
    M -->|next token| S
    S -->|finished: insert blocks| R
    S -->|output| C
```

## Results

Qwen2.5-0.5B-Instruct in float16 on one Tesla T4 on Kaggle (torch 2.11, transformers 5.20.2, one
of the two GPUs). Clients are closed-loop: each of *c* clients sends its next request the moment the
previous one returns, with no tool latency. Output lengths are fixed by the trace (EOS ignored, and
every engine checks it produced exactly those lengths), so every engine does the same work. Numbers
are truncated to the precision shown, never rounded up.

The claim this repo can defend is the **ablation**: the same engine with the prefix cache on and
off, on the same traces. Hugging Face `generate` with static batching is included as a "no serving
engine" reference point, not as a competitor: it loses for reasons paging has nothing to do with
(Python overhead per step, padding, no continuous batching).

The workloads:

- **Agent traces**: 32 trajectories x 8 steps; a 1,024-token system prompt shared by all, a
  64-128-token task, then 32-96 output tokens and a 64-256-token tool result per step; 256 requests,
  486,649 prompt tokens.
- **ShareGPT-style**: 128 independent requests; prompt and output lengths log-normal, medians 256
  and 128 tokens, clipped to 16-2,048 and 8-512; nothing shared.

There were two Kaggle sessions for loopserve and HF (a third ran vLLM, below):

| | session 1: concurrency sweep | session 2: repeats |
|---|---|---|
| plan | [kaggle/plan.txt](kaggle/plan.txt) | [kaggle/plan-repeats.txt](kaggle/plan-repeats.txt) |
| commit | `4d56f8f` (recorded as `263f69e`, see [results/COMMITS.md](results/COMMITS.md)) | `1ba82c0` |
| configurations | 1, 2, 4, 8, 16, 32 clients, once each | agent 1, 8, 32 and ShareGPT-style 1, 32 clients, 3 times each, engines interleaved; agent traces at four KV pool sizes, once each |
| warm-up | loopserve: 2 short requests per configuration; HF: one short batch per engine | the same, plus a throwaway configuration (8 agent jobs or 16 requests at the highest concurrency) before each engine's measurements |
| saved | summaries (checkpoint revision not recorded) | summaries, per-request timings, checkpoint revision `7ae5576`, effective generation settings |
| raw results | [results/t4/](results/t4/) | [results/t4-repeats/](results/t4-repeats/) |

### Session 2: repeated runs

Mean over three runs, with the min-max in brackets (`loopserve bench report results/t4-repeats/agent.json`):

**Agent traces**

| engine | clients | out tok/s | req/s | TTFT p50 ms | TTFT p95 ms | TPOT mean ms | prompt tokens computed |
|---|---:|---:|---:|---:|---:|---:|---:|
| loopserve | 1 | 41.3 (41.1-41.6) | 0.64 (0.64-0.65) | 25 (25-25) | 27 (27-27) | 24.1 (23.9-24.3) | 40,825 / 486,649 |
| loopserve | 8 | 268.0 (266.2-270.5) | 4.20 (4.17-4.24) | 25 (25-26) | 31 (30-32) | 28.2 (27.9-28.3) | 42,873 / 486,649 |
| loopserve | 32 | 764.4 (762.1-766.7) | 11.98 (11.95-12.02) | 26 (26-27) | 443 (442-445) | 36.5 (36.4-36.6) | 42,873 / 486,649 |
| cache off | 1 | 38.4 (38.0-38.9) | 0.60 (0.59-0.61) | 137 (136-137) | 222 (221-223) | 24.2 (23.9-24.4) | 486,649 / 486,649 |
| cache off | 8 | 181.7 (180.9-182.8) | 2.85 (2.83-2.86) | 153 (152-153) | 265 (264-266) | 40.1 (39.9-40.3) | 486,649 / 486,649 |
| cache off | 32 | 308.1 (307.4-308.9) | 4.83 (4.82-4.84) | 193 (192-193) | 1,536 (1,533-1,538) | 92.9 (92.7-93.1) | 486,649 / 486,649 |
| HF static | 1 | 28.1 (28.0-28.2) | 0.44 (0.43-0.44) | 419 (418-421) | 806 (804-807) | 28.9 (28.7-29.0) | 486,649 / 486,649 |
| HF static | 8 | 120.4 (120.2-120.9) | 1.88 (1.88-1.89) | 1,331 (1,330-1,332) | 2,057 (2,044-2,070) | 32.7 (32.6-32.8) | 486,649 / 486,649 |
| HF static | 32 | 133.6 (133.4-133.7) | 2.09 (2.09-2.09) | 5,489 (5,475-5,506) | 8,646 (8,616-8,666) | 104.5 (104.4-104.7) | 486,649 / 486,649 |

- **Ablation:** the prefix cache made the same engine 2.48x faster at 32 clients (2.46-2.49x
  taking the worst and best pairing of runs), 1.47x (1.45-1.49x) at 8 and 1.07x (1.05-1.09x) at 1.
  It served 91.1-91.6% of prompt tokens, and prefill time over the whole trace fell from 35.3-36.4 s
  to 5.4-6.6 s. The gain grows with concurrency because prefill, which the cache removes, is what
  stalls the decode batch: cache-off TPOT rose from 24.2 to 92.9 ms between 1 and 32 clients,
  loopserve's from 24.1 to 36.5 ms.
- Against the HF reference: 5.72x (5.69-5.74x) at 32 clients, 1.46x (1.45-1.48x) at one.

**ShareGPT-style**

| engine | clients | out tok/s | req/s | TTFT p50 ms | TTFT p95 ms | TPOT mean ms |
|---|---:|---:|---:|---:|---:|---:|
| loopserve | 1 | 41.8 (41.4-42.5) | 0.26 (0.26-0.26) | 25 (25-26) | 67 (67-68) | 23.8 (23.4-24.0) |
| loopserve | 32 | 650.6 (642.0-659.1) | 4.11 (4.06-4.17) | 28 (27-29) | 1,230 (1,226-1,233) | 32.4 (31.8-32.8) |
| cache off | 1 | 41.7 (41.3-42.2) | 0.26 (0.26-0.26) | 25 (25-25) | 68 (67-68) | 23.8 (23.5-24.0) |
| cache off | 32 | 653.8 (645.4-659.6) | 4.14 (4.08-4.17) | 28 (27-28) | 1,227 (1,222-1,231) | 32.3 (31.9-32.7) |
| HF static | 1 | 34.2 (34.1-34.4) | 0.21 (0.21-0.21) | 35 (35-35) | 186 (186-186) | 28.9 (28.7-29.0) |
| HF static | 32 | 101.6 (101.6-101.7) | 0.64 (0.64-0.64) | 3,359 (3,350-3,376) | 4,620 (4,616-4,623) | 83.2 (83.1-83.2) |

- With nothing to share, the cache-on engine was 0.16-0.69% faster than cache-off at one client
  (run by run) and 0.06-0.89% slower at 32 clients; the min-max ranges of the two overlap at both
  concurrencies. The cost of the cache on this traffic is below 1% in this data, but its sign is
  not settled.
- Continuous batching against the HF reference: 6.40x at 32 clients. (Session 1's best against
  best, below, is 5.80x.)

**KV pool size.** Agent traces with the prefix cache on, the pool shrunk from 4 GiB to 0.25 GiB
(one run each; `python scripts/readme_tables.py --kv results/t4-repeats/kv.json`):

| KV pool | blocks | clients | out tok/s | req/s | TTFT p50 / p95 ms | prompt tokens from cache | preemptions | blocks evicted |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 GiB | 1,365 | 8 | 274.1 | 4.29 | 26 / 31 | 91.1% | 0 | 2,078 |
| 0.25 GiB | 1,365 | 32 | 417.9 | 6.55 | 1,015 / 4,500 | 58.2% | 0 | 12,110 |
| 0.5 GiB | 2,730 | 8 | 269.5 | 4.22 | 26 / 30 | 91.1% | 0 | 713 |
| 0.5 GiB | 2,730 | 32 | 667.0 | 10.45 | 28 / 555 | 83.9% | 0 | 2,911 |
| 1 GiB | 5,461 | 8 | 269.6 | 4.22 | 26 / 32 | 91.1% | 0 | 0 |
| 1 GiB | 5,461 | 32 | 772.4 | 12.11 | 26 / 438 | 91.1% | 0 | 0 |
| 4 GiB | 21,845 | 8 | 271.2 | 4.25 | 25 / 31 | 91.1% | 0 | 0 |
| 4 GiB | 21,845 | 32 | 760.5 | 11.92 | 27 / 438 | 91.1% | 0 | 0 |

- At 8 clients even 0.25 GiB was enough: the tree evicted 2,078 blocks of finished trajectories but
  the hit share did not move. At 32 clients, throughput at 0.5 GiB was 12.2% below the 4 GiB run
  (83.9% of prompt tokens from cache), and at 0.25 GiB 45.0% below (58.2%, with 12,110 blocks
  evicted and TTFT p50 at 1,015 ms). Even then it beat the cache-off engine with the full 4 GiB pool
  (308.1 tok/s). The 1 GiB run was 1.5% faster than the 4 GiB one; these are single runs.
- There were no preemptions at any size. Admission only starts a prompt when its blocks and one
  growth block per running sequence are free, so a small pool shows up as fewer sequences running
  at once (mean decode batch 18.6 instead of 27.4 at 0.25 GiB and 32 clients) and as queueing in
  TTFT, not as recomputation.

**vLLM as an industrial reference.** vLLM 0.35.0 (prefix caching on, defaults otherwise) on the
same traces, one run per configuration in a third Kaggle session; setup, caveats and the full
tables are in [docs/vllm-reference.md](docs/vllm-reference.md).

| workload | clients | vLLM tok/s | loopserve tok/s (session 2) | vLLM / loopserve |
|---|---:|---:|---:|---:|
| agent | 1 | 128.5 | 41.3 (41.1-41.6) | 3.11x |
| agent | 8 | 423.5 | 268.0 (266.2-270.5) | 1.58x |
| agent | 32 | 577.8 | 764.4 (762.1-766.7) | 0.75x |
| ShareGPT-style | 1 | 148.9 | 41.8 (41.4-42.5) | 3.55x |
| ShareGPT-style | 32 | 1256.8 | 650.6 (642.0-659.1) | 1.93x |

vLLM wins everywhere except agent traces at 32 clients. Its time per output token at one client was
6.3-6.7 ms against loopserve's 23.8-24.1 ms (CUDA graphs and fused kernels, which loopserve does not
have). The agent result at 32 clients (TPOT 48.3 against 36.5 ms) was not investigated and is not a
claim that loopserve beats vLLM: it is a single run in another session, on a GPU where vLLM falls back
from FlashAttention to Triton attention.

**Across sessions.** Within session 2 the three runs of a configuration were within 2.64% of each
other (max-min over mean, worst cell). Between the sessions the same configurations differed by
more: from 4.01% slower (loopserve, agent, 8 clients) to 15.45% faster (HF, agent, 32 clients) in
session 2, with the cache-off engine 10.44% and HF 11.25-15.45% faster on agent traces at 8 and 32
clients. Kaggle does not say which host a session gets, and the cause was not found. So the
repeats bound run-to-run noise within a session, not between sessions, and ratios between engines
measured in the same session are firmer than absolute throughput.

### Session 1: concurrency sweep

One run per configuration, at 1-32 clients.

![Throughput and TTFT against concurrency on a T4](docs/t4.png)

**Agent traces**

| clients | loopserve tok/s | cache off tok/s | HF tok/s | loopserve req/s | cache off req/s | HF req/s | loopserve TTFT p50 / p95 ms | cache off TTFT p50 / p95 ms | HF TTFT p50 / p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42.9 | 39.2 | 27.9 | 0.67 | 0.61 | 0.43 | 25 / 26 | 152 / 256 | 481 / 925 |
| 2 | 81.8 | 69.6 | 55.7 | 1.28 | 1.09 | 0.87 | 24 / 26 | 153 / 254 | 335 / 537 |
| 4 | 154.3 | 115.8 | 85.7 | 2.42 | 1.81 | 1.34 | 24 / 29 | 156 / 280 | 731 / 1,155 |
| 8 | 279.2 | 175.6 | 108.3 | 4.37 | 2.75 | 1.69 | 24 / 33 | 172 / 305 | 1,575 / 2,434 |
| 16 | 484.2 | 236.2 | 115.0 | 7.59 | 3.70 | 1.80 | 25 / 273 | 190 / 495 | 3,162 / 5,102 |
| 32 | 764.5 | 279.0 | 115.7 | 11.98 | 4.37 | 1.81 | 26 / 508 | 221 / 1,747 | 6,395 / 10,367 |

- The prefix cache served 91.1-91.6% of prompt tokens: loopserve ran 40,825-42,873 of the 486,649
  prompt tokens through the model; the cache-off engine and HF ran all of them. Prefill time over
  the whole trace fell from 39.8-41.6 s to 5.5-6.5 s.
- **Ablation:** with 32 clients the cache made the same engine 2.73x faster (764.5 against 279.0
  output tok/s); with one client, 1.09x (42.9 against 39.2). The gain grows with concurrency
  because prefill, which the cache removes, is what stalls the decode batch.
- Against the HF reference, loopserve produced 6.60x the output tokens per second at 32 clients and
  1.53x at one client. HF static batching stopped scaling at 8 clients (108.3 to 115.7 tok/s from
  8 to 32), and its TTFT grows with the batch because every request waits for the whole padded
  batch to prefill.

**ShareGPT-style**

| clients | loopserve tok/s | cache off tok/s | HF tok/s | loopserve req/s | cache off req/s | HF req/s | loopserve TTFT p50 / p95 ms | cache off TTFT p50 / p95 ms | HF TTFT p50 / p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42.4 | 42.4 | 34.4 | 0.26 | 0.26 | 0.21 | 25 / 73 | 25 / 74 | 35 / 209 |
| 2 | 81.3 | 81.5 | 51.0 | 0.51 | 0.51 | 0.32 | 25 / 77 | 25 / 78 | 48 / 201 |
| 4 | 154.1 | 152.4 | 75.2 | 0.97 | 0.96 | 0.47 | 25 / 74 | 25 / 72 | 183 / 494 |
| 8 | 272.5 | 270.4 | 109.6 | 1.72 | 1.71 | 0.69 | 25 / 274 | 25 / 270 | 447 / 1,340 |
| 16 | 452.9 | 450.7 | 113.5 | 2.86 | 2.85 | 0.71 | 25 / 593 | 25 / 591 | 1,310 / 2,705 |
| 32 | 659.0 | 654.4 | 89.7 | 4.17 | 4.14 | 0.56 | 28 / 1,360 | 28 / 1,367 | 3,814 / 5,369 |

- With nothing to share, throughput with the cache on ranged from 0.353% lower to 1.087% higher
  than with it off across the six concurrency levels. These are single runs; session 2's repeats
  (above) are the better estimate.
- Continuous batching is what wins here against the HF reference: 7.34x HF at 32 clients, where
  static batches finish at the pace of their longest output. Best against best (loopserve's 659.0
  tok/s at 32 clients against HF's 113.5 at 16) it is 5.80x.

**Memory.** Paging pays back in memory more than in speed. With the prefix cache off, the peak
KV blocks in use were 213.3 MiB for ShareGPT-style at 32 clients. For HF the figure is calculated,
not measured: batch size x (longest prompt + longest output) x KV bytes per token for the largest
padded batch, which gives 960.0 MiB (921.7 MiB against 1,124.2 MiB on agent traces, where prompts
within a batch are closer in length). With the prefix cache on, finished prefixes stay in the pool
until it fills, so the blocks in use reached 645.5-645.9 MiB (agent) and 826.5 MiB (ShareGPT)
whatever the concurrency. The caveat is on the other side: loopserve allocates its whole KV pool up
front (4 GiB here), so its measured device-memory peak was 4.99-5.10 GiB at every point, while HF's
was 1.13-5.42 GiB.

**Where the paged gather costs more than it saves.** Without a custom kernel, every decode step
copies each sequence's keys and values out of their blocks into a padded tensor, in every layer.
`loopserve bench gather` times one layer's decode attention with that gather against the same
attention over a contiguous cache:

| | batch 1, 1k ctx | batch 1, 4k | batch 16, 1k | batch 16, 4k | batch 64, 1k | batch 64, 4k |
|---|---:|---:|---:|---:|---:|---:|
| T4: paged / contiguous | 1.05x | 1.17x | 1.69x | 1.64x | 1.99x | 2.04x |
| M1 (shared machine): paged / contiguous | 1.42x | 1.49x | 1.26x | 0.86x | 1.16x | 3.89x |

The M1 row is noisy: a ratio below 1 cannot be real, since the paged version does the contiguous
version's work plus a copy. Full tables: `loopserve bench report results/t4/gather.json`.

On the T4, at batch 64 and 4k context the gather alone (1,114 us) took as long as the attention
(1,062 us). Scaled to 24 layers, the extra cost at batch 16 is 1.66-6.20 ms per decode step (the
1k and 4k cells). On agent traces at 16 clients a decode step took 24.68 ms on average (27.62 s of
decode time over 1,119 decode steps, mean decode batch 14.3), so the gather is 6.7-25.1% of decode
time. (The 29.7 ms mean time per output token at 16 clients is longer than a decode step because
it also counts the prefill steps that pause running sequences.) What the paging buys on agent
traces is the shared prefix, which removed 35.3 of the 69.0 s the cache-off engine needed at 16
clients. On ShareGPT-style traffic there is no prefix to share, so the gather is pure overhead
against a contiguous cache. loopserve still beat the HF reference there, because continuous
batching and a lighter step (23.4 ms against 28.7 ms TPOT at one client) outweigh it. That is a
comparison with HF's Python generate loop, not with a contiguous-cache version of this engine,
which was not built. Two more observations:

- On MPS, gathering with per-token advanced indexing (`k_cache[slots]`) made paged attention
  1.32-3.50x slower than copying whole blocks with `index_select` (3,567 us against 1,247 us for
  one 4k sequence). On the T4 neither was consistently faster (0.79-1.08x). The engine uses the
  block copy.
- On the M1, where the gather costs more (table above), loopserve with the cache off lost to HF at
  one client on agent traces (5.2 against 6.4 tok/s), and both loopserve variants lost to HF at
  one client on ShareGPT-style requests (3.7 and 4.2 against 6.1 tok/s). With the cache on,
  loopserve won on agent traces from one client up (9.6 against 6.4 tok/s).

### Apple M1 (16 GB, MPS)

These runs shared the machine with other workloads (other Python jobs and an Ollama runner were
active), so treat them as indicative. Commands: [results/m1/run.sh](results/m1/run.sh). The agent
file holds rows from two invocations at two commits; which rows came from which is recorded in its
`meta.provenance`.

Agent traces here are 16 trajectories x 6 steps (96 requests, 159,813 prompt tokens); the
ShareGPT-style set is 24 requests. Both are smaller than on the T4 to fit the time.

**agent** on Apple M1 (MPS), one run per row

| engine | conc. | out tok/s | req/s | TTFT p50 ms | TTFT p95 ms | TPOT mean ms | prompt tokens computed | peak mem GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| loopserve | 1 | 9.6 | 0.15 | 658 | 1407 | 94.0 | 15,349 / 159,813 | 1.95 |
| loopserve | 2 | 12.1 | 0.19 | 540 | 1291 | 150.9 | 16,373 / 159,813 | 1.95 |
| loopserve | 4 | 17.1 | 0.27 | 472 | 1710 | 209.9 | 17,397 / 159,813 | 1.95 |
| loopserve | 8 | 25.2 | 0.39 | 532 | 3619 | 292.0 | 17,397 / 159,813 | 1.95 |
| loopserve-noprefix | 1 | 5.2 | 0.08 | 4561 | 6595 | 119.5 | 159,813 / 159,813 | 1.95 |
| loopserve-noprefix | 2 | 6.7 | 0.10 | 4122 | 8159 | 231.3 | 159,813 / 159,813 | 1.95 |
| loopserve-noprefix | 4 | 10.2 | 0.16 | 3529 | 8110 | 320.3 | 159,813 / 159,813 | 1.95 |
| loopserve-noprefix | 8 | 12.0 | 0.19 | 3653 | 10884 | 548.2 | 159,813 / 159,813 | 1.95 |
| hf | 1 | 6.4 | 0.10 | 3090 | 4854 | 108.3 | 159,813 / 159,813 | 0.96 |
| hf | 2 | 5.6 | 0.08 | 8573 | 12112 | 197.5 | 159,813 / 159,813 | 1.02 |
| hf | 4 | aborted by the macOS GPU watchdog | | | | | | |

**sharegpt** on Apple M1 (MPS), one run per row

| engine | conc. | out tok/s | req/s | TTFT p50 ms | TTFT p95 ms | TPOT mean ms | prompt tokens computed | peak mem GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| loopserve | 1 | 3.7 | 0.02 | 1379 | 8934 | 263.9 | 12,233 / 12,233 | 1.95 |
| loopserve | 4 | aborted by the macOS GPU watchdog | | | | | | |
| loopserve-noprefix | 1 | 4.2 | 0.02 | 1295 | 8861 | 208.3 | 12,233 / 12,233 | 1.95 |
| loopserve-noprefix | 4 | 13.0 | 0.07 | 2144 | 5417 | 292.5 | 12,233 / 12,233 | 1.95 |
| loopserve-noprefix | 8 | 14.3 | 0.08 | 3294 | 20959 | 474.0 | 12,233 / 12,233 | 1.95 |
| hf | 1 | 6.1 | 0.03 | 1285 | 5269 | 147.5 | 12,233 / 12,233 | 0.96 |
| hf | 4 | 6.0 | 0.03 | 15360 | 32177 | 276.0 | 12,233 / 12,233 | 1.05 |
| hf | 8 | 6.2 | 0.03 | 54943 | 55991 | 397.8 | 12,233 / 12,233 | 1.16 |

- With the cache on, loopserve computed 15,349-17,397 of 159,813 prompt tokens and kept TTFT p50
  at 472-658 ms, against 3.5-4.5 s with the cache off and 3.0-8.5 s for HF.
- **Three runs were aborted by macOS**, which kills GPU work that blocks the display for too long
  (`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`). HF at 4 clients on agent traces
  failed twice, so the HF agent curve stops at 2 clients. loopserve at 4 clients on ShareGPT-style
  failed once: a padded prefill of several prompts up to 2,048 tokens long ran as one step.
  Chunked prefill would avoid it; loopserve does not have it. The aborted runs are recorded in the
  result files. After an abort, that engine's larger concurrency levels were skipped, which is why
  loopserve has no ShareGPT-style row at 8 clients.
- The ShareGPT-style numbers look contention-bound: loopserve's TPOT at one client (263.9 ms) was
  higher than on the agent run with longer contexts (94.0 ms). They were not re-run.
- loopserve's peak (1.95 GiB) is mostly its preallocated 1 GiB KV pool; HF peaked at 0.96-1.16 GiB.

## Try it

```bash
pip install -e ".[dev]"
pytest -q                                  # CPU only, tiny random-weight model, no download

loopserve parity --device cpu              # 6 prompts x 32 greedy tokens vs Hugging Face generate
loopserve generate "What is a KV cache?"   # downloads Qwen/Qwen2.5-0.5B-Instruct (1 GB)

loopserve bench run --workload agent --engines loopserve,loopserve-noprefix,hf \
    --concurrency 1,2,4,8 --repeats 3 --warmup-jobs 8 --out results/mine.json
loopserve bench gather --batch 1,4,16,64 --ctx 256,1024,4096
loopserve bench report results/mine.json
python scripts/readme_tables.py results/mine.json         # side-by-side tables, as in this README
python scripts/plot_results.py results/t4 docs/t4.png   # needs matplotlib: pip install -e ".[plot]"
```

`--device` defaults to CUDA, then MPS, then CPU. The exact commands behind every number below are
in [results/m1/run.sh](results/m1/run.sh) (Apple M1) and [kaggle/plan.txt](kaggle/plan.txt),
[kaggle/plan-repeats.txt](kaggle/plan-repeats.txt) and [kaggle/plan-vllm.txt](kaggle/plan-vllm.txt)
(Kaggle T4, run through `python kaggle/build.py --user <you> --plan <plan>` and `kaggle kernels push`).

## How it works

| Module | Lines | What it does |
|---|---:|---|
| [`model.py`](src/loopserve/model.py) | ~265 | Qwen2 forward pass. Module names mirror the checkpoint, so Hugging Face weights load as they are. Each step writes the new tokens' keys and values to the slots their block tables name, gathers each sequence's context back by block table, and runs `scaled_dot_product_attention`. |
| [`blocks.py`](src/loopserve/blocks.py) | ~70 | Fixed-size KV blocks with reference counts and a free list. |
| [`radix.py`](src/loopserve/radix.py) | ~130 | Prefix cache: a tree whose nodes are full blocks keyed by their tokens. Holds one reference per cached block; evicts unreferenced leaves, least recently used first. |
| [`scheduler.py`](src/loopserve/scheduler.py) | ~200 | Iteration-level scheduling. Each step is a prefill (newly admitted prompts, uncached part only) or a decode (every running sequence, one token). Finished sequences leave between steps; preempts the newest sequence when blocks run out. |
| [`engine.py`](src/loopserve/engine.py) | ~110 | Ties them together; greedy sampling. |
| [`traces.py`](src/loopserve/traces.py), [`bench.py`](src/loopserve/bench.py), [`hf_baseline.py`](src/loopserve/hf_baseline.py) | | Seeded workloads, closed-loop drivers, metrics, the HF static-batching baseline, the gather microbenchmark. |

Design decisions worth knowing:

- **Only full blocks are shared, and full blocks are never written again.** A prefix match stops
  at the last whole block before the final prompt token, which is always recomputed (its logits
  are needed), so a sequence writes only into blocks it owns. No copy-on-write is needed. The cost
  is that even a full hit recomputes 1-16 tokens: all 16 of the final block when the prompt length
  is a multiple of the block size.
- **The tree's reference is the lock.** A cached block whose count is above one is in use by a
  running sequence and cannot be evicted; eviction takes leaves whose only reference is the tree.
- **Blocks enter the tree twice:** when a prompt finishes prefill (so requests arriving meanwhile
  share it) and when the sequence finishes (adding its output, which the next agent step re-sends).
- **Admission reserves headroom.** A prompt is admitted only if its blocks plus one growth block per
  running sequence are free (after evicting from the tree), so decode rarely has to preempt.
- **Index arithmetic happens on the CPU.** Slot mappings, query indices and output rows are built
  on the host and copied to the device in one tensor. An earlier version indexed with a boolean
  mask on the device, which forced a device sync in every layer.

## Parity

`loopserve parity` greedy-decodes six prompts with Hugging Face `generate` one at a time (no
padding), then with loopserve all six at once (batched, paged), and compares the 32 new tokens of
each:

| Device | float32 | float16 |
|---|---|---|
| CPU (M1) | 6/6 identical | not run |
| Apple M1, MPS | 6/6 identical | 6/6 identical |
| Tesla T4, CUDA | 6/6 identical | 6/6 identical |

Outputs: [results/parity-cpu-float32.txt](results/parity-cpu-float32.txt), [results/m1/](results/m1/),
[results/t4/](results/t4/). The test suite checks logits (to 1e-4) and greedy tokens against
`transformers` on a tiny random-weight config, including decode through scattered, out-of-order
block tables, prefix-cache hits and preemption. Six prompts and 32 tokens is a small
sample: float16 results can drift from Hugging Face on longer generations, where a near-tie in the
logits resolves differently.

**The baseline's generation settings.** `generate` merges the checkpoint's `generation_config.json`
into the config it is given. Qwen's sets `repetition_penalty: 1.1` and sampling settings, so an
early comparison disagreed until the baseline passed an explicit greedy config. That was not
enough for EOS: transformers treats `eos_token_id=None` as "unset" and fills in the checkpoint's
EOS ids. A local check with a tiny random-weight checkpoint whose `generation_config.json` names
the 4th greedy token as EOS stopped after 4 of 12 requested tokens on transformers 5.20.2 (the
version of the T4 run) and on 5.27.1; in a batch, the finished row was padded to the batch length.
The baseline now replaces the model's generation config with one that has no EOS, every engine
checks that each request produced exactly the trace's output length, and the effective settings are
saved with each result.

Was the archived T4 run affected? Its work and timings were not: at one client an early stop would
have left fewer step timestamps than the request needs and crashed the driver, and in larger
batches generation only ends early if every row hits EOS (the same crash), while a row that hits
EOS alone keeps being computed as padding. HF's prompt token totals also equal loopserve's
(486,649 and 51,369), and agent prompts grow by each previous output, so no output came back
short. What could have differed is the content of HF's outputs: a row that emitted EOS was filled
with the pad id afterwards, and those tokens went into the next agent prompt. Token content does
not change the cost of a step, and outputs were not saved, so whether that happened is unknown.

## Limits

- **One small model, one GPU.** Qwen2-architecture checkpoints only (tested on Qwen2.5-0.5B).
  No tensor parallelism, quantization, sampling (greedy only) or stop strings.
- **No attention kernel.** Paged attention is a gather into a padded tensor followed by SDPA. Its
  cost grows with batch x longest context in the batch; the microbenchmark put it at 1.05-2.22x a
  contiguous read on the T4. A real PagedAttention kernel reads blocks in place.
- **Prefill is padded and not chunked.** Prompts admitted together are padded to the longest, and
  a prompt longer than `--max-prefill-tokens` runs alone in one step. Prefill and decode never
  share a step, so running sequences pause while new prompts prefill. That is why TPOT p95 and TTFT
  p95 climb with concurrency (ShareGPT-style TTFT p95 at 32 clients: 1,360 ms against a p50 of 28 ms).
  On MPS, one such padded prefill ran long enough for macOS to abort it.
- **The prefix cache matches whole blocks.** 1-16 tokens per prompt (block size 16) are recomputed
  even on a full hit, 16 when the prompt length is a multiple of 16, and the tree's edges are one
  block long (not path-compressed).
  The cached blocks hold whatever the pool has room for until something needs the space, which
  inflates "KV in use" (see Memory).
- **The traces are synthetic.** Token ids are random and lengths come from seeded distributions
  chosen to look like agent loops and chat traffic. They are not fitted to real logs, and the
  ShareGPT-style set is not the ShareGPT dataset. The agent traces assume zero tool latency, which
  favours keeping the batch full. Real agents pause between steps, during which their prefix can be evicted.
- **The baseline is HF `generate` with static batches.** It is the honest "no serving engine"
  reference, and it is slow partly for reasons paging has nothing to do with:
  Python overhead per step, and padding. Two HF measurements are unexplained: at one client its
  TTFT (481 ms) and peak memory (2.05 GiB) were higher than at two clients (335 ms, 1.22 GiB) on
  agent traces. Session 2, which ran a throwaway configuration first, still measured 419 ms and
  2.05 GiB at one client (it did not run two clients), so a cold start does not explain them. One guess is a different SDPA path when no padding mask is
  passed; this was not investigated.
- **Few repeats, two sessions.** Session 2 ran five configurations per engine three times; the
  session-1 sweep, the KV-pool runs and the M1 runs ran once. Three runs give a min-max, not a
  confidence interval, and the same configuration moved by up to 15.45% between the two Kaggle
  sessions (see "Across sessions"). The M1 numbers are from a machine running other jobs.

## Related work

- **[vLLM](https://github.com/vllm-project/vllm)** introduced PagedAttention (Kwon et al., SOSP
  2023): a block-table KV cache with a custom attention kernel that reads blocks in place. loopserve
  borrows the block table and the original prefill-first scheduler, but gathers blocks into a
  padded tensor with ordinary PyTorch indexing; the gather microbenchmark above measures what that
  shortcut costs, and [docs/vllm-reference.md](docs/vllm-reference.md) runs vLLM itself on the same
  traces.
- **[SGLang](https://github.com/sgl-project/sglang)** introduced RadixAttention (Zheng et al.,
  2024): a radix tree over cached tokens with LRU eviction and reference counting. loopserve's tree
  is the block-granular version (edges one block long, not path-compressed).
- **[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)** is a compact vLLM reimplementation
  with prefix caching, CUDA graphs, tensor parallelism and FlashAttention, none of which loopserve
  has; the two were not benchmarked against each other. loopserve is smaller, runs on MPS and CPU,
  and its contribution is the agent-trace workload and the measured break-even, not the engine.

## Development

```bash
pip install -e ".[dev]"
pytest -q && ruff check . && ruff format --check .
LOOPSERVE_REAL_MODEL=1 pytest -q -k real    # also checks parity on the real model (downloads it)
```

MIT licence.
