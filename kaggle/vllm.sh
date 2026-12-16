#!/usr/bin/env bash
# Optional last step of the Kaggle plan: vLLM on the same traces, in its own virtualenv (outside
# /kaggle/working, so it is not saved as output) so its torch does not replace Kaggle's.
# Usage (from /kaggle/working): bash loopserve-src/kaggle/vllm.sh
set -uo pipefail
env=/tmp/vllm-env
t0=$(date +%s)
python -m venv "$env" && . "$env/bin/activate" || { echo "could not create a virtualenv"; exit 1; }
if ! timeout 900 pip install -q vllm; then
  echo "vLLM did not install within 15 minutes (or failed); skipping"
  exit 1
fi
pip install -q --no-deps -e loopserve-src
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
echo "installed in $(( $(date +%s) - t0 )) s"
python loopserve-src/scripts/vllm_bench.py --workload agent --trajectories 32 --steps 8 --concurrency 1,8,32 --out results/vllm-agent.json
python loopserve-src/scripts/vllm_bench.py --workload sharegpt --requests 128 --concurrency 1,8,32 --out results/vllm-sharegpt.json
echo "vLLM step took $(( $(date +%s) - t0 )) s"
