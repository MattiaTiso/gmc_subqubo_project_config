#!/usr/bin/env bash

# Run from any directory; every generated path remains relative to this project.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

INSTANCE_SEEDS=({43..51})
SOLVER_TYPE="${SOLVER_TYPE:-exact}"
NUM_READS=100
NUM_SWEEPS=500
SAMPLER_SEED=2
EXACT_MAX_VARIABLES=16
N_RUNS="${N_RUNS:-10}"

# The selected CSV is reset once per experiment, before its complete k batch.
RESET_CSV="${RESET_CSV:-1}"
OVERWRITE="${OVERWRITE:-1}"
RERUN="${RERUN:-1}"

# Optional space-separated k grid, for example:
# SOLVER_TYPE=neal K_VALUES="2 4 8 16 32 64 128" bash baseline_job.sh
# Empty retains the original N/16 target for each dimension.
K_VALUES=""
PYTHON_BIN="${PYTHON_BIN:-python}"

RUN_FLAGS=(--stop-on-error)
if [[ "$OVERWRITE" == "1" ]]; then
    RUN_FLAGS+=(--overwrite)
fi
if [[ "$RERUN" == "1" ]]; then
    RUN_FLAGS+=(--rerun)
fi

for INSTANCE_SEED in "${INSTANCE_SEEDS[@]}"; do

    EXPERIMENT_ID_=(
        "posiform_n512_seed${INSTANCE_SEED}_Advantage2_system4"
        "posiform_n1024_seed${INSTANCE_SEED}_Advantage2_system4"
        #"posiform_n2048_seed${INSTANCE_SEED}_Advantage2_system4"
        "posiform_n128_seed${INSTANCE_SEED}_Advantage2_system4"
        "posiform_n256_seed${INSTANCE_SEED}_Advantage2_system4"
    )

    for EXPERIMENT_ID in "${EXPERIMENT_ID_[@]}"; do
        if [[ "${EXPERIMENT_ID}" == *"n128"* ]]; then
            N=128
            K=8
        elif [[ "${EXPERIMENT_ID}" == *"n256"* ]]; then
            N=256
            K=16
        elif [[ "${EXPERIMENT_ID}" == *"n512"* ]]; then
            N=512
            K=32
        elif [[ "${EXPERIMENT_ID}" == *"n1024"* ]]; then
            N=1024
            K=64
        elif [[ "${EXPERIMENT_ID}" == *"n2048"* ]]; then
            N=2048
            K=128
        fi

        echo "Running baseline for experiment: $EXPERIMENT_ID"

        BASELINE_CSV="baseline_tests/${EXPERIMENT_ID}/baseline_results_${SOLVER_TYPE}.csv"
        if [[ "$RESET_CSV" == "1" ]]; then
            mkdir -p "$(dirname "$BASELINE_CSV")"
            rm -f -- "$BASELINE_CSV"
            echo "[RESET] $BASELINE_CSV (once before the k batch)"
        fi

        if [[ -n "$K_VALUES" ]]; then
            read -r -a K_LIST <<< "$K_VALUES"
        else
            K_LIST=("$K")
        fi

        for K in "${K_LIST[@]}"; do
            if [[ "${SOLVER_TYPE}" == "exact" && $(((N + K - 1) / K)) -gt "${EXACT_MAX_VARIABLES}" ]]; then
                echo "[SKIP] exact backend: n=${N}, k=${K} exceeds ${EXACT_MAX_VARIABLES} variables per balanced SubQUBO"
                continue
            fi

            "$PYTHON_BIN" run_baseline.py \
                --template configs/subqubo_config_baseline.json \
                --experiment-id "${EXPERIMENT_ID}" \
                --n "${N}" \
                --k "${K}" \
                --topology Advantage2_system4 \
                --instance-seed "${INSTANCE_SEED}" \
                --baseline-seed 52 \
                --n-runs "${N_RUNS}" \
                --solver-type "${SOLVER_TYPE}" \
                --num-reads "${NUM_READS}" \
                --num-sweeps "${NUM_SWEEPS}" \
                --sampler-seed "${SAMPLER_SEED}" \
                --exact-max-variables "${EXACT_MAX_VARIABLES}" \
                "${RUN_FLAGS[@]}"
        done
    done
done
