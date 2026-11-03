#!/usr/bin/env bash
# Reproduce benchmarks/RESULTS.md: 3 methods x 3 seeds on the MNIST test set.
# Usage: bash benchmarks/run_all.sh [parallel_jobs] [threads_per_job]
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${1:-3}; THREADS=${2:-4}
mkdir -p benchmarks/logs
for seed in 0 1 2; do
  for m in "--rule eprop --feedback symmetric" "--rule eprop --feedback random" "--rule bptt"; do
    echo "$m --seed $seed"
  done
done | xargs -P "$JOBS" -I{} sh -c \
  "python benchmarks/smnist.py {} --split test --threads $THREADS > \"benchmarks/logs/\$(echo '{}' | tr -d ' -')\".log 2>&1"
python benchmarks/report.py
