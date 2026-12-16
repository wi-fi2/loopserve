#!/bin/sh
# The Apple M1 runs, in the order they were made. Run from the repo root.
set -x
loopserve parity --device mps --dtype float32 --prompts 6 --max-new 32 > results/m1/parity-mps-float32.txt
loopserve parity --device mps --dtype float16 --prompts 6 --max-new 32 > results/m1/parity-mps-float16.txt
loopserve bench gather --device mps --dtype float16 --batch 1,4,16,64 --ctx 256,1024,4096 --out results/m1/gather.json
# This run crashed at hf c=4 (macOS aborted the GPU command buffer); the line after it retried hf at 4 and 8.
# The rows up to hf c=2 come from the first run (commit 263f69e, now 4d56f8f; see results/COMMITS.md). The retry,
# made before --append kept metadata, replaced the "meta" block in agent.json with its own (commit 597b81e,
# now da87791, and its argv). meta.provenance in agent.json records the split.
loopserve bench run --workload agent --device mps --dtype float16 --trajectories 16 --steps 6 --concurrency 1,2,4,8 --kv-gb 1 --out results/m1/agent.json
loopserve bench run --workload agent --device mps --dtype float16 --trajectories 16 --steps 6 --concurrency 4,8 --kv-gb 1 --engines hf --append --out results/m1/agent.json
# Reduced from 48 requests at 1,2,4,8 clients to keep the M1 runs within a few hours.
loopserve bench run --workload sharegpt --device mps --dtype float16 --requests 24 --concurrency 1,4,8 --kv-gb 1 --out results/m1/sharegpt.json
