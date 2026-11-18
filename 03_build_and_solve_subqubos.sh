#!/usr/bin/env bash
#set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs experiments

# -------------------- USER PARAMETERS --------------------
N_VALUES=(128 256 512 1024)
K_VALUES=(2 4 8 16 32 64 128)
# Override from the environment, e.g. K_VALUES_OVERRIDE="8 16 32 64".
if [[ -n "${K_VALUES_OVERRIDE:-}" ]]; then
    read -r -a K_VALUES <<< "$K_VALUES_OVERRIDE"
fi
#for N in "${N_VALUES[@]}"; do
#    K_VALUES+=("$((N / 16))")
#done
#echo "K_VALUES: ${K_VALUES[*]}"
INSTANCE_SEEDS=({43..51}) 
# Override from the environment, e.g. INSTANCE_SEEDS="52 72".
if [[ -n "${INSTANCE_SEEDS_OVERRIDE:-}" ]]; then
    read -r -a INSTANCE_SEEDS <<< "$INSTANCE_SEEDS_OVERRIDE"
fi
NUM_READS=100
ANNEALING_TIME=20
PYTHON_BIN="${PYTHON_BIN:-python}"
OVERWRITE_SUBQUBO=1
OVERWRITE_DWAVE=0
# Number of independent QPU solves per clustering. The clustering and the
# SubQUBO build run once; only the solve is repeated.
N_SOLVE_RUNS="${N_SOLVE_RUNS:-5}"
# Set BUILD_ONLY=1 to rebuild the SubQUBOs (and their timing block) without
# submitting anything to the QPU.
BUILD_ONLY="${BUILD_ONLY:-0}"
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

            mkdir -p "$SUBQUBO_DIR" "$DWAVE_DIR"

            echo "[CONFIG] $RESOLVED_CONFIG"
            "$PYTHON_BIN" configs/render_config.py \
                --template configs/subqubo_config.json \
                --output "$RESOLVED_CONFIG" \
                --set EXPERIMENT_ID="$EXPERIMENT_ID" \
                --set SOLVER_TYPE="$SOLVER_TYPE" \
                --set K="$K" \
                --set NUM_READS="$NUM_READS" \
                --set ANNEALING_TIME="$ANNEALING_TIME" \
                --set DWAVE_OUTPUT_DIR="experiments/${EXPERIMENT_ID}/dwave/k${K}"

            if [[ ! -f "$DECOMPOSITION_FILE" || ! -f "$SUBQUBOS_FILE" || "$OVERWRITE_SUBQUBO" == "1" ]]; then
                echo "[RUN] Building sub-QUBOs for ${EXPERIMENT_ID}, k=${K}"
                "$PYTHON_BIN" build_subqubos_local.py \
                        --config "$RESOLVED_CONFIG" \
                    2>&1 | tee "logs/${EXPERIMENT_ID}_subqubo_k${K}.log"
            else
                echo "[SKIP] Sub-QUBOs already exist for ${EXPERIMENT_ID}, k=${K}"
            fi

             # The clustering and the SubQUBO build above run once. Only the
             # solve is repeated, so the timing variance of the end-to-end
             # measurement comes from the QPU alone.
             if [[ "$BUILD_ONLY" == "1" ]]; then
                 echo "[SKIP] BUILD_ONLY=1: QPU solve skipped for ${EXPERIMENT_ID}, k=${K}"
                 echo "[INFO] Finished processing ${EXPERIMENT_ID}, k=${K}"
                 continue
             fi

             for ((RUN = 1; RUN <= N_SOLVE_RUNS; RUN++)); do
                 RUN_DIR="${DWAVE_DIR}/run${RUN}"
                 RUN_CONFIG="${RUN_DIR}/solver_config_k${K}_run${RUN}.resolved.json"
                 DWAVE_RESULT_FILE="${RUN_DIR}/dwave_results.json"
                 DWAVE_ARRAYS_FILE="${RUN_DIR}/dwave_solutions.npz"

                 if [[ -f "$DWAVE_RESULT_FILE" && -f "$DWAVE_ARRAYS_FILE" && "$OVERWRITE_DWAVE" != "1" ]]; then
                     echo "[SKIP] D-Wave run ${RUN} already exists for ${EXPERIMENT_ID}, k=${K}"
                     continue
                 fi

                 mkdir -p "$RUN_DIR"
                 "$PYTHON_BIN" configs/render_config.py \
                     --template configs/subqubo_config.json \
                     --output "$RUN_CONFIG" \
                     --set EXPERIMENT_ID="$EXPERIMENT_ID" \
                     --set SOLVER_TYPE="$SOLVER_TYPE" \
                     --set K="$K" \
                     --set NUM_READS="$NUM_READS" \
                     --set ANNEALING_TIME="$ANNEALING_TIME" \
                     --set DWAVE_OUTPUT_DIR="experiments/${EXPERIMENT_ID}/dwave/k${K}/run${RUN}"

                 echo "[RUN] Solving sub-QUBOs on D-Wave for ${EXPERIMENT_ID}, k=${K}, run=${RUN}"
                 "$PYTHON_BIN" solve_dwave.py \
                     --config "$RUN_CONFIG" \
                     --run-id "$RUN" \
                     2>&1 | tee "logs/${EXPERIMENT_ID}_dwave_k${K}_run${RUN}.log"
             done
             echo "[INFO] Finished processing ${EXPERIMENT_ID}, k=${K}"
        done
    done
done
