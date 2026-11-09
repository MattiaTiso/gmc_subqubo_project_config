#!/usr/bin/env bash

#set -euo pipefail


# ============================================================
# PROJECT SETUP
# ============================================================

PROJECT_ROOT="$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)"

VENV_PATH="/leonardo/home/userexternal/mtiso000/spectral_qubo_partition/qvenv"

source "${VENV_PATH}/bin/activate"

cd "$PROJECT_ROOT"

mkdir -p logs
mkdir -p logs/jobs_outerr


# ============================================================
# USER PARAMETERS
# ============================================================
N_VALUES=(128 256 512 1024)
K_VALUES=(2 4 8 16 32 64 128)
INSTANCE_SEEDS=({62..71})

DENSE_EIGEN_THRESHOLD=1

GMC_REPOSITORY="/leonardo/home/userexternal/mtiso000/spectral_qubo_partition"
GMC_MODULE="gmc_cupy_multibin_patch"

K_NN=5
MAX_ITER=50
LAM_INIT=1.0
LAM_FACTOR=2.0
TOL=1e-12

PYTHON_BIN="${PYTHON_BIN:-python}"

# Supported values:
#   slurm
#   direct
EXECUTION_MODE="${EXECUTION_MODE:-slurm}"

# Set OVERWRITE=1 to repeat GMC runs even when clusters.json exists.
OVERWRITE=1 #"${OVERWRITE:-0}"


# ============================================================
# ENVIRONMENT VALIDATION
# ============================================================

if [[ ! -x "$(command -v "$PYTHON_BIN")" ]]; then
    echo "Python interpreter not found: $PYTHON_BIN" >&2
    exit 1
fi

if [[ ! -f "configs/render_config.py" ]]; then
    echo "Missing file: configs/render_config.py" >&2
    exit 1
fi

if [[ ! -f "configs/gmc_config.json" ]]; then
    echo "Missing file: configs/gmc_config.json" >&2
    exit 1
fi

if [[ "$EXECUTION_MODE" == "slurm" ]]; then
    if [[ ! -f "jobs/run_gmc.slurm" ]]; then
        echo "Missing file: jobs/run_gmc.slurm" >&2
        exit 1
    fi

    if ! command -v sbatch >/dev/null 2>&1; then
        echo "The sbatch command is not available." >&2
        exit 1
    fi
fi



# ============================================================
# GENERATE GMC CONFIGURATIONS AND RUN JOBS
# ============================================================
for INSTANCE_SEED in "${INSTANCE_SEEDS[@]}"; do
    for N in "${N_VALUES[@]}"; do
        EXPERIMENT_DIR="experiments/posiform_n${N}_seed${INSTANCE_SEED}_Advantage2_system4" #"$(dirname "$QUBO_DIR")"
        EXPERIMENT_ID="posiform_n${N}_seed${INSTANCE_SEED}_Advantage2_system4" #$(basename "$EXPERIMENT_DIR")"

        GMC_INPUT_JSON="${EXPERIMENT_DIR}/qubo/gmc_input.json"
        GMC_INPUT_NPZ="${EXPERIMENT_DIR}/qubo/gmc_input.npz"
        QUBO_DIR="${EXPERIMENT_DIR}/qubo"

        echo
        echo "============================================================"
        echo "Experiment: $EXPERIMENT_ID"
        echo "QUBO directory: $QUBO_DIR"
        echo "============================================================"

        if [[ ! -f "$GMC_INPUT_JSON" ]]; then
            echo \
                "[SKIP] Missing GMC metadata: $GMC_INPUT_JSON" \
                >&2
            continue
        fi

        if [[ ! -f "$GMC_INPUT_NPZ" ]]; then
            echo \
                "[SKIP] Missing GMC numerical input: $GMC_INPUT_NPZ" \
                >&2
            continue
        fi

        for K in "${K_VALUES[@]}"; do
            OUTPUT_DIR="${EXPERIMENT_DIR}/gmc/k${K}"
            RESOLVED_CONFIG="${OUTPUT_DIR}/gmc_config_k${K}.resolved.json"
            RESULT_FILE="${OUTPUT_DIR}/clusters.json"

            echo
            echo "Processing k=$K"

            if [[ -f "$RESULT_FILE" && "$OVERWRITE" != "1" ]]; then
                echo \
                    "[SKIP] GMC result already available: $RESULT_FILE"
                continue
            fi

            mkdir -p "$OUTPUT_DIR"

            echo "[CONFIG] Generating $RESOLVED_CONFIG"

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

            if [[ ! -f "$RESOLVED_CONFIG" ]]; then
                echo \
                    "Resolved configuration was not generated: $RESOLVED_CONFIG" \
                    >&2
                exit 1
            fi

            CONFIG_ABSOLUTE="$(
                realpath "$RESOLVED_CONFIG"
            )"

            if [[ ! -f "$CONFIG_ABSOLUTE" ]]; then
                echo \
                    "Resolved configuration not found: $CONFIG_ABSOLUTE" \
                    >&2
                exit 1
            fi


            # ====================================================
            # SLURM EXECUTION
            # ====================================================

            if [[ "$EXECUTION_MODE" == "slurm" ]]; then
            JOB_NAME="gmc_${EXPERIMENT_ID}_k${K}_${DENSE_EIGEN_THRESHOLD}"

                # Avoid excessively long Slurm job names.
                JOB_NAME="${JOB_NAME:0:120}"

                echo "[SUBMIT] $EXPERIMENT_ID k=$K"
                echo "         job=$JOB_NAME"
                echo "         config=$CONFIG_ABSOLUTE"

                sbatch \
                    --job-name="$JOB_NAME" \
                    --export="ALL,GMC_CONFIG=${CONFIG_ABSOLUTE}" \
                    jobs/run_gmc.slurm


            # ====================================================
            # DIRECT EXECUTION
            # ====================================================

            elif [[ "$EXECUTION_MODE" == "direct" ]]; then
                LOG_FILE="logs/${EXPERIMENT_ID}_gmc_k${K}.log"

                echo "[RUN] $EXPERIMENT_ID k=$K"
                echo "      config=$CONFIG_ABSOLUTE"
                echo "      log=$LOG_FILE"

                "$PYTHON_BIN" run_gmc_cluster.py \
                    --config "$CONFIG_ABSOLUTE" \
                    2>&1 \
                    | tee "$LOG_FILE"


            # ====================================================
            # INVALID EXECUTION MODE
            # ====================================================

            else
                echo \
                    "Unsupported EXECUTION_MODE: $EXECUTION_MODE" \
                    >&2
                echo \
                    "Supported values are: slurm, direct" \
                    >&2
                exit 1
            fi
        done
    done
done

echo
echo "GMC submission procedure completed."
``