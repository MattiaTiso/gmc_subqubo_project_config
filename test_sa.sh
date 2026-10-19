#!/usr/bin/env bash

#set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

EXPERIMENT_ID="posiform_n128_seed42_Advantage2_system4"

echo "Running minimal simulated annealing test"
echo "Experiment: ${EXPERIMENT_ID}"
echo "k: 8"
echo "Reads: 100"
echo "Sweeps: 1000"

python run_baseline.py \
    --template configs/subqubo_config_baseline.json \
    --experiment-id "${EXPERIMENT_ID}" \
    --n 128 \
    --k 8 \
    --topology Advantage2_system4 \
    --instance-seed 42 \
    --baseline-seed 42 \
    --n-runs 1 \
    --solver-type exact \
    --num-reads 100 \
    --num-sweeps 1000 \
    --sampler-seed 42 \
    --stop-on-error \
    --overwrite \
    --rerun \
    

echo
echo "Minimal simulated annealing test completed."