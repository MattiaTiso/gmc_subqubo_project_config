#!/usr/bin/env bash

#set -euo pipefail


# ============================================================
# PROJECT SETUP
# ============================================================

PROJECT_ROOT="$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)"

cd "$PROJECT_ROOT"

mkdir -p logs


# ============================================================
# USER PARAMETERS
# ============================================================

K_VALUES=(2 4 8 16 32 64 128)

NUM_READS=1000
ANNEALING_TIME=20

PYTHON_BIN="${PYTHON_BIN:-python}"

OVERWRITE_SUBQUBO=1 #"${OVERWRITE_SUBQUBO:-1}"
OVERWRITE_DWAVE=1 #"${OVERWRITE_DWAVE:-1}"


# ============================================================
# ERROR LOGGING
# ============================================================

DEBUG_LOG="logs/03_build_and_solve_debug.log"

exec > >(tee -a "$DEBUG_LOG") 2>&1

trap '
    exit_code=$?

    echo
    echo "============================================================"
    echo "[ERROR] 03_build_and_solve_subqubos.sh failed"
    echo "Exit code: $exit_code"
    echo "Line: ${BASH_LINENO[0]}"
    echo "Command: $BASH_COMMAND"
    echo "Log file: $DEBUG_LOG"
    echo "============================================================"

    exit "$exit_code"
' ERR


# ============================================================
# VALIDATION
# ============================================================

if [[ ! -d "experiments" ]]; then
    echo "Missing experiments directory." >&2
    exit 1
fi

if [[ ! -f "configs/render_config.py" ]]; then
    echo "Missing configs/render_config.py" >&2
    exit 1
fi

if [[ ! -f "configs/subqubo_config.json" ]]; then
    echo "Missing configs/subqubo_config.json" >&2
    exit 1
fi

if [[ ! -f "build_subqubos_local.py" ]]; then
    echo "Missing build_subqubos_local.py" >&2
    exit 1
fi

if [[ ! -f "solve_dwave.py" ]]; then
    echo "Missing solve_dwave.py" >&2
    exit 1
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python interpreter not found: $PYTHON_BIN" >&2
    exit 1
fi


# ============================================================
# COUNT EXPERIMENTS
# ============================================================

NUM_EXPERIMENTS="$(
    find experiments \
        -mindepth 1 \
        -maxdepth 1 \
        -type d \
        | wc -l \
        | tr -d ' '
)"

if [[ "$NUM_EXPERIMENTS" -eq 0 ]]; then
    echo "No experiment directories found under experiments/." >&2
    exit 1
fi

echo "Found $NUM_EXPERIMENTS experiment directories."


# ============================================================
# PROCESS EXPERIMENTS
# ============================================================

find experiments \
    -mindepth 1 \
    -maxdepth 1 \
    -type d \
    | sort \
    | while IFS= read -r EXPERIMENT_DIR; do

        EXPERIMENT_ID="$(basename "$EXPERIMENT_DIR")"
        INSTANCE_JSON="${EXPERIMENT_DIR}/qubo/instance.json"
        INSTANCE_ARRAYS="${EXPERIMENT_DIR}/qubo/instance_arrays.npz"

        echo
        echo "============================================================"
        echo "Experiment: $EXPERIMENT_ID"
        echo "Directory: $EXPERIMENT_DIR"
        echo "============================================================"

        if [[ ! -f "$INSTANCE_JSON" ]]; then
            echo "[SKIP] Missing instance file: $INSTANCE_JSON"
            continue
        fi

        if [[ ! -f "$INSTANCE_ARRAYS" ]]; then
            echo "[SKIP] Missing instance arrays: $INSTANCE_ARRAYS"
            continue
        fi


        # ====================================================
        # PROCESS K VALUES
        # ====================================================

        for K in "${K_VALUES[@]}"; do

            CLUSTER_DIR="${EXPERIMENT_DIR}/gmc/k${K}"
            CLUSTERS_FILE="${CLUSTER_DIR}/clusters.json"

            SUBQUBO_DIR="${EXPERIMENT_DIR}/subqubo/k${K}"
            DWAVE_DIR="${EXPERIMENT_DIR}/dwave/k${K}"

            RESOLVED_CONFIG="${SUBQUBO_DIR}/subqubo_config_k${K}.resolved.json"

            DECOMPOSITION_FILE="${SUBQUBO_DIR}/decomposition.json"
            SUBQUBOS_FILE="${SUBQUBO_DIR}/subqubos.npz"

            DWAVE_RESULT_FILE="${DWAVE_DIR}/dwave_results.json"
            DWAVE_ARRAYS_FILE="${DWAVE_DIR}/dwave_solutions.npz"

            echo
            echo "Processing k=$K"

            if [[ ! -f "$CLUSTERS_FILE" ]]; then
                echo \
                    "[SKIP] Missing clusters for " \
                    "$EXPERIMENT_ID k=$K: $CLUSTERS_FILE"
                continue
            fi

            mkdir -p "$SUBQUBO_DIR"
            mkdir -p "$DWAVE_DIR"


            # ================================================
            # RENDER CONFIGURATION
            # ================================================

            echo "[CONFIG] $RESOLVED_CONFIG"

            "$PYTHON_BIN" configs/render_config.py \
                --template configs/subqubo_config.json \
                --output "$RESOLVED_CONFIG" \
                --set EXPERIMENT_ID="$EXPERIMENT_ID" \
                --set K="$K" \
                --set NUM_READS="$NUM_READS" \
                --set ANNEALING_TIME="$ANNEALING_TIME"

            if [[ ! -f "$RESOLVED_CONFIG" ]]; then
                echo \
                    "Resolved configuration was not generated: " \
                    "$RESOLVED_CONFIG" \
                    >&2
                exit 1
            fi

            CONFIG_ABSOLUTE="$(
                cd "$(dirname "$RESOLVED_CONFIG")"
                printf '%s/%s\n' \
                    "$(pwd)" \
                    "$(basename "$RESOLVED_CONFIG")"
            )"

            echo "Resolved configuration: $CONFIG_ABSOLUTE"


            # ================================================
            # BUILD SUB-QUBOS
            # ================================================

            if [[ \
                ! -f "$DECOMPOSITION_FILE" \
                || ! -f "$SUBQUBOS_FILE" \
                || "$OVERWRITE_SUBQUBO" == "1" \
            ]]; then

                echo \
                    "[RUN] Building sub-QUBOs for " \
                    "$EXPERIMENT_ID k=$K"

                "$PYTHON_BIN" build_subqubos_local.py \
                    --config "$CONFIG_ABSOLUTE" \
                    2>&1 \
                    | tee "logs/${EXPERIMENT_ID}_subqubo_k${K}.log"

            else
                echo \
                    "[SKIP] Sub-QUBOs already built for " \
                    "$EXPERIMENT_ID k=$K"
            fi


            # ================================================
            # VALIDATE SUB-QUBO OUTPUT
            # ================================================

            if [[ ! -f "$DECOMPOSITION_FILE" ]]; then
                echo \
                    "Missing decomposition after sub-QUBO construction: " \
                    "$DECOMPOSITION_FILE" \
                    >&2
                exit 1
            fi

            if [[ ! -f "$SUBQUBOS_FILE" ]]; then
                echo \
                    "Missing sub-QUBO arrays after construction: " \
                    "$SUBQUBOS_FILE" \
                    >&2
                exit 1
            fi


            # ================================================
            # SOLVE ON D-WAVE
            # ================================================

            if [[ \
                ! -f "$DWAVE_RESULT_FILE" \
                || ! -f "$DWAVE_ARRAYS_FILE" \
                || "$OVERWRITE_DWAVE" == "1" \
            ]]; then

                echo \
                    "[RUN] Solving sub-QUBOs on D-Wave for " \
                    "$EXPERIMENT_ID k=$K"

                "$PYTHON_BIN" solve_dwave.py \
                    --config "$CONFIG_ABSOLUTE" \
                    2>&1 \
                    | tee "logs/${EXPERIMENT_ID}_dwave_k${K}.log"

            else
                echo \
                    "[SKIP] D-Wave result already available for " \
                    "$EXPERIMENT_ID k=$K"
            fi

        done
    done


echo
echo "============================================================"
echo "Sub-QUBO construction and D-Wave solution completed."
echo "Debug log: $DEBUG_LOG"
echo "============================================================"