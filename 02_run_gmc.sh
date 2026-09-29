#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

# -------------------- USER PARAMETERS --------------------
K_VALUES=(2 4 8)
DENSE_EIGEN_THRESHOLD=16
GMC_REPOSITORY="/cluster/path/to/gmc_repository"
GMC_MODULE="gmc_cupy_multibin_patch"
K_NN=5
MAX_ITER=50
LAM_INIT=1.0
LAM_FACTOR=2.0
TOL=1e-8
PYTHON_BIN="${PYTHON_BIN:-python}"
EXECUTION_MODE="${EXECUTION_MODE:-slurm}"  # slurm or direct
OVERWRITE="${OVERWRITE:-0}"
# ---------------------------------------------------------

mapfile -t INSTANCE_DIRS < <(find experiments -mindepth 2 -maxdepth 2 -type d -name qubo | sort)

if [[ ${#INSTANCE_DIRS[@]} -eq 0 ]]; then
    echo "No generated QUBO instances found under experiments/*/qubo" >&2
    exit 1
fi

for QUBO_DIR in "${INSTANCE_DIRS[@]}"; do
    EXPERIMENT_DIR="$(dirname "$QUBO_DIR")"
    EXPERIMENT_ID="$(basename "$EXPERIMENT_DIR")"

    if [[ ! -f "$QUBO_DIR/gmc_input.json" || ! -f "$QUBO_DIR/gmc_input.npz" ]]; then
        echo "[SKIP] incomplete GMC input for $EXPERIMENT_ID" >&2
        continue
    fi

    for K in "${K_VALUES[@]}"; do
        OUTPUT_DIR="${EXPERIMENT_DIR}/gmc/k${K}"
        RESOLVED_CONFIG="${OUTPUT_DIR}/gmc_config_k${K}.resolved.json"
        RESULT_FILE="${OUTPUT_DIR}/clusters.json"

        if [[ -f "$RESULT_FILE" && "$OVERWRITE" != "1" ]]; then
            echo "[SKIP] GMC already available for $EXPERIMENT_ID k=$K"
            continue
        fi

        mkdir -p "$OUTPUT_DIR"
        "$PYTHON_BIN" configs/render_config.py \
            --template configs/gmc_config.json \
            --output "$RESOLVED_CONFIG" \
            --set EXPERIMENT_ID="$EXPERIMENT_ID" \
            --set K="$K" \
            --set GMC_REPOSITORY="$GMC_REPOSITORY" \
            --set GMC_MODULE="$GMC_MODULE" \
            --set K_NN="$K_NN" \
            --set MAX_ITER="$MAX_ITER" \
            --set LAM_INIT="$LAM_INIT" \
            --set LAM_FACTOR="$LAM_FACTOR" \
            --set TOL="$TOL" \
            --set DENSE_EIGEN_THRESHOLD="$DENSE_EIGEN_THRESHOLD"

        if [[ "$EXECUTION_MODE" == "slurm" ]]; then
            echo "[SUBMIT] $EXPERIMENT_ID k=$K"
            sbatch \
                --export=ALL,GMC_CONFIG="$RESOLVED_CONFIG",PYTHON_BIN="$PYTHON_BIN" \
                --job-name="gmc_n${EXPERIMENT_ID#posiform_n}_k${K}" \
                run_gmc.slurm
        elif [[ "$EXECUTION_MODE" == "direct" ]]; then
            echo "[RUN] $EXPERIMENT_ID k=$K"
            "$PYTHON_BIN" run_gmc_cluster.py \
                --config "$RESOLVED_CONFIG" \
                2>&1 | tee "logs/${EXPERIMENT_ID}_gmc_k${K}.log"
        else
            echo "Unsupported EXECUTION_MODE=$EXECUTION_MODE" >&2
            exit 1
        fi
    done
done
