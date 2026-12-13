#!/usr/bin/env bash
# Full paper-profile grid on one GPU machine, then the report.
#   bash scripts/run_all.sh                 # GPU 0, 3 jobs on it
#   GPUS=0,1,2,3 JOBS_PER_GPU=4 bash scripts/run_all.sh
# Resumable: finished runs (metrics.json present) are skipped, so just re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}
JOBS_PER_GPU=${JOBS_PER_GPU:-3}
CONFIG=${CONFIG:-configs/paper.yaml}
PROFILE=$(python -c "import sys; sys.path.insert(0, '.'); from cdexp.run import load_config; print(load_config('$CONFIG')['profile'])")

# 0) (optional) sanity checks on the data pipeline, one market each
for m in kospi200 kosdaq150 sp500 ndx100 sox; do
  PYTHONPATH=. python tests/check_data.py "$m"
done

# 1) seed 0 for every market x model x method first, so a complete first table exists early
python -m cdexp.run_grid --config "$CONFIG" --seeds 0 --gpus "$GPUS" --jobs-per-gpu "$JOBS_PER_GPU"
python -m cdexp.report --profile "$PROFILE"

# 2) remaining seeds
python -m cdexp.run_grid --config "$CONFIG" --gpus "$GPUS" --jobs-per-gpu "$JOBS_PER_GPU"
python -m cdexp.report --profile "$PROFILE"
