# vLLM on the same traces (reference point)

vLLM is the industrial engine loopserve borrows its block table from. This page runs it on the same
closed-loop traces as loopserve, on the same kind of GPU, so the README's numbers have a production
reference next to them. It is a reference point, not a tuned comparison.

## How it was run

- **Where:** a Kaggle Tesla T4 (compute capability 7.5), in a third Kaggle session, separate from
  the loopserve sessions. Plan: [kaggle/plan-vllm.txt](../kaggle/plan-vllm.txt), commit `c825ff8`,
  script [scripts/vllm_bench.py](../scripts/vllm_bench.py), log
  [results/t4-repeats/vllm-kernel.log](../results/t4-repeats/vllm-kernel.log).
- **vLLM 0.35.0** (torch 2.14.0+cu130), installed into its own virtualenv in 218 s. The whole step,
  install plus both workloads, took 782 s.
- **Settings:** `dtype=float16`, `enable_prefix_caching=True`, `gpu_memory_utilization=0.85`,
  `max_model_len=8192`, everything else default. The log shows what the defaults resolved to on this
  GPU: chunked prefill with `max_num_batched_tokens=2048`, CUDA graphs (piecewise and full), the
  `TRITON_ATTN` attention backend (FlashAttention 2 needs compute capability 8.0), vLLM's
  "Transformers modeling backend" for the model, and a 10.64 GiB KV cache (14,528 blocks; loopserve's
  pool was 4 GiB).
- **Requests:** greedy (temperature 0), `ignore_eos=True` and `min_tokens = max_tokens`, so every
  request produces exactly the trace's output length; the driver checks this. Clients are closed-loop
  as in `loopserve bench run`, driving `LLMEngine.add_request` / `step` directly. The prefix cache is
  reset before each configuration; each workload's process ran a 4-job warm-up first.
- **One run per configuration.** Peak device memory was not measured: vLLM's engine core runs in a
  separate process (the result files record 0 for it, which is not a measurement).
- **First attempt:** the vLLM step at the end of session 2 ([kaggle/plan-repeats.txt](../kaggle/plan-repeats.txt))
  failed before installing anything. Kaggle's Python 3.13 has no `ensurepip`, so `python -m venv`
  could not create the environment (`results/t4-repeats/kernel.log`, last lines). The script now
  uses `uv`, which also fetched Python 3.12.

## Results

loopserve's numbers are session 2's means, with min-max over three runs. Numbers are truncated, not
rounded. Generated with `python scripts/readme_tables.py --vllm results/t4-repeats/vllm-agent.json results/t4-repeats/agent.json`.

**Agent traces** (256 requests, 486,649 prompt tokens)

| clients | vLLM tok/s | vLLM req/s | vLLM TTFT p50 / p95 ms | vLLM TPOT ms | loopserve tok/s | vLLM / loopserve |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128.5 | 2.01 | 73 / 118 | 6.7 | 41.3 (41.1-41.6) | 3.11x |
| 8 | 423.5 | 6.64 | 103 / 188 | 16.6 | 268.0 (266.2-270.5) | 1.58x |
| 32 | 577.8 | 9.06 | 215 / 544 | 48.3 | 764.4 (762.1-766.7) | 0.75x |

vLLM served 440,000 of the 486,649 prompt tokens from its prefix cache (90.4%) at every concurrency;
loopserve served 443,776-445,824.

**ShareGPT-style** (128 requests, nothing shared)

| clients | vLLM tok/s | vLLM req/s | vLLM TTFT p50 / p95 ms | vLLM TPOT ms | loopserve tok/s | vLLM / loopserve |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 148.9 | 0.94 | 27 / 159 | 6.3 | 41.8 (41.4-42.5) | 3.55x |
| 8 | 744.3 | 4.71 | 44 / 226 | 9.3 | 272.5 (session 1, one run) | 2.73x |
| 32 | 1256.8 | 7.95 | 84 / 1,484 | 19.5 | 650.6 (642.0-659.1) | 1.93x |

## What it shows

- **vLLM is much faster per token at low concurrency.** At one client its time per output token was
  6.3-6.7 ms against loopserve's 23.8-24.1 ms. That gap is the engine, not paging: CUDA graphs remove
  the per-layer Python and kernel-launch overhead that dominates a 0.5B model's decode step, and
  loopserve has neither CUDA graphs nor fused kernels.
- **On ShareGPT-style traffic vLLM stays ahead** at every concurrency measured (1.93-3.55x).
- **On agent traces at 32 clients vLLM was slower** (577.8 against 764.4 tok/s, 0.75x), with a TPOT
  of 48.3 ms against loopserve's 36.5 ms. This was not investigated, and it should not be read as
  loopserve beating vLLM: it is one run in a different Kaggle session (session 1 and 2 differed by up
  to 15.45% on the same configuration), on a GPU where vLLM cannot use its FlashAttention kernels and
  fell back to Triton attention and the Transformers modeling backend, with default settings. Plausible
  causes, all untested: chunked prefill mixes up to 2,048 prompt tokens into decode steps, so running
  sequences pay for every newly arriving agent step; and Triton attention over 32 sequences with
  1-4k-token contexts on a T4 may be slower than SDPA over a padded batch.
- vLLM's prefix cache found slightly fewer cached tokens than loopserve's (440,000 against
  443,776-445,824). vLLM hashes full blocks too; the difference was not traced.
