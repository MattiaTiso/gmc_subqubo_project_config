#!/usr/bin/env bash
#set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# -------------------- SCREENING PARAMETERS --------------------
SOLVER_TYPE="${SOLVER_TYPE:-neal}"  # neal | exact

N_VALUES=(128)
INSTANCE_SEEDS=({42..51})
K_VALUES=(2 4 8 16 32 64 128)

NUM_READS="${NUM_READS:-100}"
NUM_SWEEPS="${NUM_SWEEPS:-1000}"
SAMPLER_SEED="${SAMPLER_SEED:-42}"
EXACT_MAX_VARIABLES="${EXACT_MAX_VARIABLES:-16}"

# Present only because the shared template also retains the D-Wave section.
# It is not used by Neal or ExactSolver.
ANNEALING_TIME="${ANNEALING_TIME:-20}"

PYTHON_BIN="${PYTHON_BIN:-python}"
OVERWRITE="${OVERWRITE:-0}"
TOPOLOGY="Advantage2_system4"
# --------------------------------------------------------------

if [[ "$SOLVER_TYPE" != "neal" && "$SOLVER_TYPE" != "exact" ]]; then
    echo "[ERROR] SOLVER_TYPE must be 'neal' or 'exact', received: $SOLVER_TYPE" >&2
    exit 1
fi

for required in \
    configs/render_config.py \
    configs/subqubo_config_screening.json \
    solve_dwave.py
do
    if [[ ! -f "$required" ]]; then
        echo "[ERROR] Missing required file: $required" >&2
        exit 1
    fi
done

mkdir -p logs screening_tests
LOG_FILE="logs/04_solve_gmc_screening_${SOLVER_TYPE}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

RUNS=0
SKIPS=0

for N in "${N_VALUES[@]}"; do
    for INSTANCE_SEED in "${INSTANCE_SEEDS[@]}"; do
        EXPERIMENT_ID="posiform_n${N}_seed${INSTANCE_SEED}_${TOPOLOGY}"

        INSTANCE_FILE="experiments/${EXPERIMENT_ID}/qubo/instance.json"
        INSTANCE_ARRAYS="experiments/${EXPERIMENT_ID}/qubo/instance_arrays.npz"

        if [[ ! -f "$INSTANCE_FILE" || ! -f "$INSTANCE_ARRAYS" ]]; then
            echo "[SKIP] Missing QUBO instance for ${EXPERIMENT_ID}"
            SKIPS=$((SKIPS + 1))
            continue
        fi

        for K in "${K_VALUES[@]}"; do
            SUBQUBO_DIR="experiments/${EXPERIMENT_ID}/subqubo/k${K}"
            DECOMPOSITION_FILE="${SUBQUBO_DIR}/decomposition.json"
            SUBQUBOS_FILE="${SUBQUBO_DIR}/subqubos.npz"

            if [[ ! -f "$DECOMPOSITION_FILE" || ! -f "$SUBQUBOS_FILE" ]]; then
                echo "[SKIP] Missing GMC SubQUBOs: experiment=${EXPERIMENT_ID}, k=${K}"
                SKIPS=$((SKIPS + 1))
                continue
            fi

            # Cheap pre-check for balanced clusters. solve_dwave.py still performs
            # the definitive check on every actual SubQUBO before ExactSolver runs.
            if [[ "$SOLVER_TYPE" == "exact" ]]; then
                MAX_BALANCED_SIZE=$(((N + K - 1) / K))
                if (( MAX_BALANCED_SIZE > EXACT_MAX_VARIABLES )); then
                    echo "[SKIP] exact: experiment=${EXPERIMENT_ID}, k=${K}, estimated max size=${MAX_BALANCED_SIZE} > ${EXACT_MAX_VARIABLES}"
                    SKIPS=$((SKIPS + 1))
                    continue
                fi
            fi

            OUTPUT_DIR="screening_tests/${EXPERIMENT_ID}/${SOLVER_TYPE}/gmc/k${K}"
            CONFIG_FILE="${OUTPUT_DIR}/solver_config.resolved.json"
            RESULT_FILE="${OUTPUT_DIR}/solver_results.json"
            SOLUTIONS_FILE="${OUTPUT_DIR}/solver_solutions.npz"

            if [[ -f "$RESULT_FILE" && -f "$SOLUTIONS_FILE" && "$OVERWRITE" != "1" ]]; then
                echo "[SKIP] Results already exist: experiment=${EXPERIMENT_ID}, solver=${SOLVER_TYPE}, k=${K}"
                SKIPS=$((SKIPS + 1))
                continue
            fi

            mkdir -p "$OUTPUT_DIR"

            "$PYTHON_BIN" configs/render_config.py \
                --template configs/subqubo_config_screening.json \
                --output "$CONFIG_FILE" \
                --set EXPERIMENT_ID="$EXPERIMENT_ID" \
                --set K="$K" \
                --set SOLVER_TYPE="$SOLVER_TYPE" \
                --set NUM_READS="$NUM_READS" \
                --set ANNEALING_TIME="$ANNEALING_TIME" \
                --set NUM_SWEEPS="$NUM_SWEEPS" \
                --set SAMPLER_SEED="$SAMPLER_SEED" \
                --set EXACT_MAX_VARIABLES="$EXACT_MAX_VARIABLES"

            echo "[RUN] solver=${SOLVER_TYPE}, experiment=${EXPERIMENT_ID}, k=${K}"
            "$PYTHON_BIN" solve_dwave.py \
                --config "$CONFIG_FILE" \
                2>&1 | tee "logs/${EXPERIMENT_ID}_${SOLVER_TYPE}_gmc_k${K}.log"

            # ExactSolver can intentionally skip the full k configuration when
            # an actual cluster exceeds the threshold. In that case no result is produced.
            if [[ ! -f "$RESULT_FILE" || ! -f "$SOLUTIONS_FILE" ]]; then
                echo "[SKIP] Solver produced no output: experiment=${EXPERIMENT_ID}, solver=${SOLVER_TYPE}, k=${K}"
                SKIPS=$((SKIPS + 1))
                continue
            fi

            RUNS=$((RUNS + 1))
        done
    done
done

echo
echo "[DONE] GMC screening solve completed"
echo "       Solver:        ${SOLVER_TYPE}"
echo "       Completed:     ${RUNS}"
echo "       Skipped:       ${SKIPS}"
echo "       Output root:   screening_tests/"
echo "       Main log:      ${LOG_FILE}"
