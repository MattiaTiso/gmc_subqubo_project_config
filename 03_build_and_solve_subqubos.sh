#!/usr/bin/env bash
#set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs experiments

# -------------------- USER PARAMETERS --------------------
N_VALUES=(128 256 512 1024)
K_VALUES=(2 4 8 16 32 64 128)
#for N in "${N_VALUES[@]}"; do
#    K_VALUES+=("$((N / 16))")
#done
#echo "K_VALUES: ${K_VALUES[*]}"
INSTANCE_SEEDS=({43..51}) 
NUM_READS=100
ANNEALING_TIME=20
PYTHON_BIN="${PYTHON_BIN:-python}"
OVERWRITE_SUBQUBO=1
OVERWRITE_DWAVE=0
TOPOLOGY="Advantage2_system4"
SOLVER_TYPE="dwave" 
# ---------------------------------------------------------

DEBUG_LOG="logs/03_build_and_solve_subqubos_debug.log"
exec > >(tee -a "$DEBUG_LOG") 2>&1

trap 'code=$?; echo "[ERROR] line ${BASH_LINENO[0]}: $BASH_COMMAND"; exit "$code"' ERR

for required in \
    configs/render_config.py \
    configs/subqubo_config.json \
    build_subqubos_local.py \
    solve_dwave.py
do
    if [[ ! -f "$required" ]]; then
        echo "Missing $required" >&2
        exit 1
    fi
done


for N in "${N_VALUES[@]}"; do
    for INSTANCE_SEED in "${INSTANCE_SEEDS[@]}"; do
        EXPERIMENT_ID="posiform_n${N}_seed${INSTANCE_SEED}_${TOPOLOGY}"
        INSTANCE_FILE="experiments/${EXPERIMENT_ID}/qubo/instance.json"
        INSTANCE_ARRAYS="experiments/${EXPERIMENT_ID}/qubo/instance_arrays.npz"


        if [[ ! -f "$INSTANCE_FILE" || ! -f "$INSTANCE_ARRAYS" ]]; then
            echo "[SKIP] Missing QUBO data for ${EXPERIMENT_ID}"
            continue
        fi

        for K in "${K_VALUES[@]}"; do # K=$((N /16))
            CLUSTERS_FILE="experiments/${EXPERIMENT_ID}/gmc/k${K}/clusters.json"

            if [[ ! -f "$CLUSTERS_FILE" ]]; then
                echo "[SKIP] Missing clusters: ${CLUSTERS_FILE}"
                continue
            fi

            SUBQUBO_DIR="experiments/${EXPERIMENT_ID}/subqubo/k${K}"
            DWAVE_DIR="experiments/${EXPERIMENT_ID}/dwave/k${K}"
            RESOLVED_CONFIG="${SUBQUBO_DIR}/subqubo_config_k${K}.resolved.json"
            DECOMPOSITION_FILE="${SUBQUBO_DIR}/decomposition.json"
            SUBQUBOS_FILE="${SUBQUBO_DIR}/subqubos.npz"
            DWAVE_RESULT_FILE="${DWAVE_DIR}/dwave_results.json"
            DWAVE_ARRAYS_FILE="${DWAVE_DIR}/dwave_solutions.npz"

            mkdir -p "$SUBQUBO_DIR" "$DWAVE_DIR"

            echo "[CONFIG] $RESOLVED_CONFIG"
            "$PYTHON_BIN" configs/render_config.py \
                --template configs/subqubo_config.json \
                --output "$RESOLVED_CONFIG" \
                --set EXPERIMENT_ID="$EXPERIMENT_ID" \
                --set SOLVER_TYPE="$SOLVER_TYPE" \
                --set K="$K" \
                --set NUM_READS="$NUM_READS" \
                --set ANNEALING_TIME="$ANNEALING_TIME"

            if [[ ! -f "$DECOMPOSITION_FILE" || ! -f "$SUBQUBOS_FILE" || "$OVERWRITE_SUBQUBO" == "1" ]]; then
                echo "[RUN] Building sub-QUBOs for ${EXPERIMENT_ID}, k=${K}"
                "$PYTHON_BIN" build_subqubos_local.py \
                        --config "$RESOLVED_CONFIG" \
                    2>&1 | tee "logs/${EXPERIMENT_ID}_subqubo_k${K}.log"
            else
                echo "[SKIP] Sub-QUBOs already exist for ${EXPERIMENT_ID}, k=${K}"
            fi

             #if [[ ! -f "$DWAVE_RESULT_FILE" || ! -f "$DWAVE_ARRAYS_FILE" || "$OVERWRITE_DWAVE" == "1" ]]; then
             #    echo "[RUN] Solving sub-QUBOs on D-Wave for ${EXPERIMENT_ID}, k=${K}"
             #    "$PYTHON_BIN" solve_dwave.py \
             #        --config "$RESOLVED_CONFIG" \
             #        2>&1 | tee "logs/${EXPERIMENT_ID}_dwave_k${K}.log"
             #else
             #    echo "[SKIP] D-Wave outputs already exist for ${EXPERIMENT_ID}, k=${K}"
             #fi
             echo "[INFO] Finished processing ${EXPERIMENT_ID}, k=${K}"
        done
    done
done
