# loopserve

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

Qwen2.5-0.5B-Instruct in float16. The main numbers come from one Tesla T4 on Kaggle (torch 2.11,
transformers 5.20, one of the two GPUs), run with [kaggle/plan.txt](kaggle/plan.txt) at commit
`263f69e`. Clients are closed-loop: each of *c* clients sends its next request the moment the
previous one returns, with no tool latency. Output lengths are fixed by the trace (EOS ignored), so
every engine does the same work. Raw results: [results/t4/](results/t4/).

![Throughput and TTFT against concurrency on a T4](docs/t4.png)

**Agent traces** (32 trajectories x 8 steps; 1,024-token system prompt shared by all, 64-128-token
task, 32-96 output tokens and a 64-256-token tool result per step; 256 requests, 486,649 prompt
tokens):

| clients | loopserve tok/s | prefix cache off | HF static | loopserve TTFT p50 | HF TTFT p50 |
|---:|---:|---:|---:|---:|---:|
| 1 | 43.0 | 39.2 | 28.0 | 25 ms | 482 ms |
| 4 | 154.3 | 115.9 | 85.8 | 25 ms | 732 ms |
| 8 | 279.2 | 175.6 | 108.3 | 25 ms | 1,575 ms |
| 16 | 484.2 | 236.3 | 115.1 | 25 ms | 3,162 ms |
| 32 | 764.6 | 279.1 | 115.7 | 27 ms | 6,396 ms |

- The prefix cache served 91-92% of prompt tokens: loopserve ran 40,825-42,873 of the 486,649
  prompt tokens through the model; the other two engines ran all of them. Prefill time over the
  whole trace fell from about 40 s to about 6 s.
- With 32 clients, loopserve produced 6.6x the output tokens per second of HF static batching and
  2.7x the same engine with the cache off. With one client it was 1.5x HF and 1.1x cache-off.
- HF static batching stopped scaling at 8 clients (108 to 116 tok/s from 8 to 32), and its TTFT
  grows with the batch because every request waits for the whole padded batch to prefill.

**ShareGPT-style** (128 independent requests; prompt and output lengths log-normal, medians 256
and 128 tokens, clipped to 16-2,048 and 8-512; nothing shared):

| clients | loopserve tok/s | prefix cache off | HF static | loopserve TPOT mean | HF TPOT mean |
|---:|---:|---:|---:|---:|---:|
| 1 | 42.4 | 42.4 | 34.5 | 23.5 ms | 28.8 ms |
| 4 | 154.1 | 152.5 | 75.3 | 24.8 ms | 27.9 ms |
| 8 | 272.6 | 270.5 | 109.6 | 25.9 ms | 29.0 ms |
| 16 | 453.0 | 450.8 | 113.6 | 27.8 ms | 42.4 ms |
| 32 | 659.0 | 654.4 | 89.7 | 32.1 ms | 93.3 ms |

- With nothing to share, the prefix cache cost nothing measurable: with it on, throughput was
  within 1% of cache-off at every concurrency (from 0.4% lower to 1.0% higher, which is noise).
- Continuous batching is what wins here: 7.3x HF at 32 clients, where static batches finish at the
  pace of their longest output.

**Memory.** Paging pays back in memory more than in speed. The KV cache the requests needed at
peak, with the prefix cache off, was 213 MiB for ShareGPT-style at 32 clients against 960 MiB for
HF's padded batches (922 MiB against 1,124 MiB on agent traces, where prompts within a batch are
closer in length). With the prefix cache on, finished prefixes stay in the pool until it fills, so
the blocks in use reached 646 MiB (agent) and 827 MiB (ShareGPT) whatever the concurrency. The
caveat is on the other side: loopserve allocates its whole KV pool up front (4 GiB here), so its
device-memory peak was about 5.0 GiB at every point, while HF's was 1.1-5.4 GiB.

**Where the paged gather costs more than it saves.** Without a custom kernel, every decode step
copies each sequence's keys and values out of their blocks into a padded tensor, in every layer.
`loopserve bench gather` times one layer's decode attention with that gather against the same
attention over a contiguous cache:

| | batch 1, 1k ctx | batch 1, 4k | batch 16, 1k | batch 16, 4k | batch 64, 1k | batch 64, 4k |
|---|---:|---:|---:|---:|---:|---:|
| T4: paged / contiguous | 1.06x | 1.18x | 1.70x | 1.65x | 1.99x | 2.05x |
| M1 (shared machine): paged / contiguous | 1.42x | 1.50x | 1.27x | 0.87x | 1.16x | 3.90x |

The M1 row is noisy: a ratio below 1 cannot be real, since the paged version does the contiguous
version's work plus a copy. Full tables: `loopserve bench report results/t4/gather.json`.

On the T4, at batch 64 and 4k context the gather alone (1,115 us) took as long as the attention
(1,063 us). Scaled to 24 layers, the extra cost at batch 16 is 1.7-6.2 ms per decode step (the
1k and 4k cells), against a measured 29.8 ms step on agent traces at 16 clients: 6-21% of decode
time. What it buys on agent traces is the shared prefix, which removed 35 of the 69 s the cache-off
engine needed at 16 clients. On ShareGPT-style traffic there is no prefix to share, so the gather
is pure overhead against a contiguous cache. loopserve still beat HF there, because continuous
batching and a lighter step (23.5 ms against 28.8 ms TPOT at one client) outweigh it. That is a
comparison with HF's Python generate loop, not with a contiguous-cache version of this engine,
which was not built. Two more observations:

- On MPS, gathering with per-token advanced indexing (`k_cache[slots]`) made paged attention
  1.3-3.5x slower than copying whole blocks with `index_select` (3,568 us against 1,248 us for one
  4k sequence). On the T4 neither was consistently faster (0.79-1.09x). The engine uses the block copy.
- On the M1, where the gather costs more (table above), loopserve with the cache off lost to HF at
  one client on agent traces (5.3 against 6.4 tok/s), and both loopserve variants lost to HF at
  one client on ShareGPT-style requests (3.7 and 4.3 against 6.1 tok/s). With the cache on,
  loopserve won on agent traces from one client up (9.7 against 6.4 tok/s).

### Apple M1 (16 GB, MPS)

These runs shared the machine with other workloads (other Python jobs and an Ollama runner were
active), so treat them as indicative. The same decode forward measured 42 ms and 80 ms on
different runs. Commands: [results/m1/run.sh](results/m1/run.sh).

Agent traces here are 16 trajectories x 6 steps (96 requests, 159,813 prompt tokens); the
ShareGPT-style set is 24 requests. Both are smaller than on the T4 to fit the time.

**agent** on Apple M1 (MPS), Qwen/Qwen2.5-0.5B-Instruct float16

| engine | conc. | out tok/s | req/s | TTFT p50 ms | TTFT p95 ms | TPOT mean ms | prompt tokens computed | peak mem GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| loopserve | 1 | 9.7 | 0.15 | 658 | 1407 | 94.1 | 15,349 / 159,813 | 1.95 |
| loopserve | 2 | 12.1 | 0.19 | 540 | 1291 | 150.9 | 16,373 / 159,813 | 1.95 |
| loopserve | 4 | 17.2 | 0.27 | 473 | 1710 | 209.9 | 17,397 / 159,813 | 1.95 |
| loopserve | 8 | 25.2 | 0.40 | 532 | 3619 | 292.1 | 17,397 / 159,813 | 1.95 |
| loopserve-noprefix | 1 | 5.3 | 0.08 | 4562 | 6595 | 119.6 | 159,813 / 159,813 | 1.95 |
| loopserve-noprefix | 2 | 6.7 | 0.11 | 4122 | 8160 | 231.3 | 159,813 / 159,813 | 1.95 |
| loopserve-noprefix | 4 | 10.2 | 0.16 | 3530 | 8110 | 320.3 | 159,813 / 159,813 | 1.95 |
| loopserve-noprefix | 8 | 12.1 | 0.19 | 3654 | 10884 | 548.3 | 159,813 / 159,813 | 1.95 |
| hf | 1 | 6.4 | 0.10 | 3090 | 4855 | 108.4 | 159,813 / 159,813 | 0.97 |
| hf | 2 | 5.6 | 0.09 | 8574 | 12113 | 197.6 | 159,813 / 159,813 | 1.02 |
| hf | 4 | aborted by the macOS GPU watchdog | | | | | | |

**sharegpt** on Apple M1 (MPS), Qwen/Qwen2.5-0.5B-Instruct float16

| engine | conc. | out tok/s | req/s | TTFT p50 ms | TTFT p95 ms | TPOT mean ms | prompt tokens computed | peak mem GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| loopserve | 1 | 3.7 | 0.02 | 1379 | 8934 | 264.0 | 12,233 / 12,233 | 1.95 |
| loopserve | 4 | aborted by the macOS GPU watchdog | | | | | | |
| loopserve-noprefix | 1 | 4.3 | 0.02 | 1295 | 8862 | 208.4 | 12,233 / 12,233 | 1.95 |
| loopserve-noprefix | 4 | 13.1 | 0.07 | 2145 | 5418 | 292.6 | 12,233 / 12,233 | 1.95 |
| loopserve-noprefix | 8 | 14.3 | 0.08 | 3294 | 20959 | 474.1 | 12,233 / 12,233 | 1.95 |
| hf | 1 | 6.1 | 0.03 | 1285 | 5269 | 147.6 | 12,233 / 12,233 | 0.96 |
| hf | 4 | 6.1 | 0.03 | 15360 | 32178 | 276.1 | 12,233 / 12,233 | 1.05 |
| hf | 8 | 6.2 | 0.04 | 54944 | 55992 | 397.8 | 12,233 / 12,233 | 1.16 |

- With the cache on, loopserve computed 15,349-17,397 of 159,813 prompt tokens and kept TTFT p50
  at 473-658 ms, against 3.5-4.6 s with the cache off and 3.1-8.6 s for HF.
- **Three runs were aborted by macOS**, which kills GPU work that blocks the display for too long
  (`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`). HF at 4 clients on agent traces
  failed twice, so the HF agent curve stops at 2 clients. loopserve at 4 clients on ShareGPT-style
  failed once: a padded prefill of several prompts up to 2,048 tokens long ran as one step.
  Chunked prefill would avoid it; loopserve does not have it. The aborted runs are recorded in the
  result files. After an abort, that engine's larger concurrency levels were skipped, which is why
  loopserve has no ShareGPT-style row at 8 clients.
- The ShareGPT-style numbers look contention-bound: loopserve's TPOT at one client (264 ms) was
  higher than on the agent run with longer contexts (94 ms). They were not re-run.
- loopserve's peak (1.95 GiB) is mostly its preallocated 1 GiB KV pool; HF peaked at 0.96-1.16 GiB.

## Try it

```bash
pip install -e ".[dev]"
pytest -q                                  # CPU only, tiny random-weight model, no download

loopserve parity --device cpu              # 6 prompts x 32 greedy tokens vs Hugging Face generate
loopserve generate "What is a KV cache?"   # downloads Qwen/Qwen2.5-0.5B-Instruct (1 GB)

loopserve bench run --workload agent --engines loopserve,loopserve-noprefix,hf \
    --concurrency 1,2,4,8 --out results/mine.json
loopserve bench gather --batch 1,4,16,64 --ctx 256,1024,4096
loopserve bench report results/mine.json
python scripts/plot_results.py results/t4 docs/t4.png   # needs matplotlib: pip install -e ".[plot]"
```

`--device` defaults to CUDA, then MPS, then CPU. The exact commands behind every number below are
in [results/m1/run.sh](results/m1/run.sh) (Apple M1) and [kaggle/plan.txt](kaggle/plan.txt)
(Kaggle T4, run through `python kaggle/build.py --user <you>` and `kaggle kernels push`).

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
  at the last whole block, and the last prompt token is always recomputed (its logits are needed),
  so a sequence writes only into blocks it owns. No copy-on-write is needed.
- **The tree's reference is the lock.** A cached block whose count is above one is in use by a
  running sequence and cannot be evicted; eviction takes leaves whose only reference is the tree.
- **Blocks enter the tree twice:** when a prompt finishes prefill (so requests arriving meanwhile
  share it) and when the sequence finishes (adding its output, which the next agent step re-sends).
- **Admission reserves headroom.** A prompt is admitted only if its blocks plus one growth block per
  running sequence are free (after evicting from the tree), so decode rarely has to preempt.
- **Index arithmetic happens on the CPU.** Slot mappings, query indices and output rows are built
  on the host and copied to the device in one tensor. An earlier version indexed with a boolean
  mask on the device, which forced a device sync in every layer; on MPS that made a batch-1 decode
  forward take 155 ms instead of 42 ms.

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
[results/t4/](results/t4/). On CPU in float32 a full-sequence prefill gives logits equal to
Hugging Face's to the last bit (max absolute difference 0.0). The test suite runs the same checks
against `transformers` on a tiny random-weight config, including decode through scattered,
out-of-order block tables, prefix-cache hits and preemption. Six prompts and 32 tokens is a small
sample: float16 results can drift from Hugging Face on longer generations, where a near-tie in the
logits resolves differently.

A first comparison disagreed on 2 of 3 prompts. The cause was the baseline, not the model:
`generate` applies the checkpoint's `generation_config.json`, and Qwen's sets
`repetition_penalty: 1.1`. The baseline now passes an explicit greedy config.

## Limits

- **One small model, one GPU.** Qwen2-architecture checkpoints only (tested on Qwen2.5-0.5B).
  No tensor parallelism, quantization, sampling (greedy only) or stop strings.
- **No attention kernel.** Paged attention is a gather into a padded tensor followed by SDPA. Its
  cost grows with batch x longest context in the batch; the microbenchmark put it at 1.06-2.23x a
  contiguous read on the T4. A real PagedAttention kernel reads blocks in place.
- **Prefill is padded and not chunked.** Prompts admitted together are padded to the longest, and
  a prompt longer than `--max-prefill-tokens` runs alone in one step. Prefill and decode never
  share a step, so running sequences pause while new prompts prefill. That is why TPOT p95 and TTFT
  p95 climb with concurrency (ShareGPT-style TTFT p95 at 32 clients: 1,361 ms against a p50 of 29 ms).
  On MPS, one such padded prefill ran long enough for macOS to abort it.
- **The prefix cache matches whole blocks.** Up to 15 tokens per prompt (block size 16) are
  recomputed even on a full hit, and the tree's edges are one block long (not path-compressed).
  The cached blocks hold whatever the pool has room for until something needs the space, which
  inflates "KV in use" (see Memory).
- **The traces are synthetic.** Token ids are random and lengths come from seeded distributions
  chosen to look like agent loops and chat traffic. They are not fitted to real logs, and the
  ShareGPT-style set is not the ShareGPT dataset. The agent traces assume zero tool latency, which
  favours keeping the batch full. Real agents pause between steps, during which their prefix can be evicted.
- **The baseline is HF `generate` with static batches, not vLLM or SGLang.** It is the honest
  "no serving engine" reference, and it is slow partly for reasons paging has nothing to do with:
  Python overhead per step, and padding. Two HF measurements are unexplained: at one client its
  TTFT (482 ms) and peak memory (2.05 GiB) were higher than at two clients (335 ms, 1.23 GiB) on
  agent traces. One guess is a different SDPA path when no padding mask is passed; this was not
  investigated.
- **Each configuration ran once.** There are no repeats or confidence intervals. The T4 numbers
  are from one Kaggle session; the M1 numbers are from a machine running other jobs.

## Related work

- **[vLLM](https://github.com/vllm-project/vllm)** introduced PagedAttention (Kwon et al., SOSP
  2023): a block-table KV cache with a custom attention kernel that reads blocks in place. loopserve
  borrows the block table and the original prefill-first scheduler, but gathers blocks into a
  padded tensor with ordinary PyTorch indexing; the gather microbenchmark above measures what that
  shortcut costs.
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
