#!/usr/bin/env bash
#set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# -------------------- SCREENING PARAMETERS --------------------
# Active screening step:
SOLVER_TYPE="${SOLVER_TYPE:-exact}"       # neal | exact | dwave
METHOD="${METHOD:-balanced}"
N_VALUES=(128 256)
INSTANCE_SEEDS=({42..51})
K_VALUES=(2 4 8 16 32 64 128)

# Set to 1 to rebuild the instance-level CSV from the active selection above.
# Recommended when changing N_VALUES, INSTANCE_SEEDS, K_VALUES, or SOLVER_TYPE.
RESET_INSTANCE_SUMMARY="${RESET_INSTANCE_SUMMARY:-1}"

BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-10000}"
CONFIDENCE="${CONFIDENCE:-0.95}"
STATISTICAL_SEED="${STATISTICAL_SEED:-12345}"
ALPHA="${ALPHA:-0.05}"
MIN_INSTANCES="${MIN_INSTANCES:-5}"
DPI="${DPI:-300}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TOPOLOGY="Advantage2_system4"
# --------------------------------------------------------------

ANALYSIS_DIR="analysis/${SOLVER_TYPE}"
PLOTS_DIR="${ANALYSIS_DIR}/plots"
INSTANCE_SUMMARY="${ANALYSIS_DIR}/quality_by_instance.csv"
CONFIGURATION_SUMMARY="${ANALYSIS_DIR}/quality_by_configuration.csv"
STATISTICAL_TESTS="${ANALYSIS_DIR}/statistical_tests.csv"
BEST_CANDIDATES="${ANALYSIS_DIR}/best_candidates.csv"
LOG_FILE="${ANALYSIS_DIR}/analysis_job.log"

mkdir -p "$PLOTS_DIR"
exec > >(tee "$LOG_FILE") 2>&1

for required in \
    analyze_baseline.py \
    aggregate_results.py \
    run_statistical_tests.py \
    select_candidates.py \
    plot_quality_metrics.py
do
    if [[ ! -f "$required" ]]; then
        echo "[ERROR] Missing required script: $required" >&2
        exit 1
    fi
done

if [[ "$RESET_INSTANCE_SUMMARY" == "1" ]]; then
    rm -f "$INSTANCE_SUMMARY"
fi

ANALYSED=0
SKIPPED=0

for N in "${N_VALUES[@]}"; do
    for INSTANCE_SEED in "${INSTANCE_SEEDS[@]}"; do
        EXPERIMENT_ID="posiform_n${N}_seed${INSTANCE_SEED}_${TOPOLOGY}"
        BASELINE_CSV="baseline_tests/${EXPERIMENT_ID}/baseline_results_${SOLVER_TYPE}.csv"
        INSTANCE_ARRAYS="experiments/${EXPERIMENT_ID}/qubo/instance_arrays.npz"

        if [[ ! -f "$BASELINE_CSV" ]]; then
            echo "[SKIP] Missing baseline CSV: $BASELINE_CSV"
            SKIPPED=$((SKIPPED + 1))
            continue
        fi

        if [[ ! -f "$INSTANCE_ARRAYS" ]]; then
            echo "[SKIP] Missing instance arrays: $INSTANCE_ARRAYS"
            SKIPPED=$((SKIPPED + 1))
            continue
        fi

        for K in "${K_VALUES[@]}"; do
            if [[ "$SOLVER_TYPE" == "dwave" ]]; then
                METHOD_RESULTS="experiments/${EXPERIMENT_ID}/dwave/k${K}/dwave_results.json"
            else
                METHOD_RESULTS="screening_tests/${EXPERIMENT_ID}/${SOLVER_TYPE}/gmc/k${K}/solver_results.json"
            fi

            # Analyze only combinations that contain at least one successful
            # baseline row for this experiment and k.
            if ! "$PYTHON_BIN" - "$BASELINE_CSV" "$EXPERIMENT_ID" "$K" <<'PY'
import csv
import sys

csv_path, experiment_id, expected_k = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(csv_path, newline="", encoding="utf-8") as stream:
    found = any(
        row.get("experiment_id") == experiment_id
        and int(row.get("k", -1)) == expected_k
        and row.get("status", "success") == "success"
        for row in csv.DictReader(stream)
    )
raise SystemExit(0 if found else 1)
PY
            then
                echo "[SKIP] No successful baseline rows: experiment=${EXPERIMENT_ID}, k=${K}"
                SKIPPED=$((SKIPPED + 1))
                continue
            fi

            echo "[ANALYZE] solver=${SOLVER_TYPE}, experiment=${EXPERIMENT_ID}, k=${K}"
            "$PYTHON_BIN" analyze_baseline.py \
                --baseline-csv "$BASELINE_CSV" \
                --experiment-id "$EXPERIMENT_ID" \
                --k "$K" \
                --method "$METHOD" \
                --method-results "$METHOD_RESULTS" \
                --instance-arrays "$INSTANCE_ARRAYS" \
                --summary-output "$INSTANCE_SUMMARY"

            ANALYSED=$((ANALYSED + 1))
        done
    done
done

if [[ "$ANALYSED" -eq 0 ]]; then
    echo "[ERROR] No valid experiment/k combination was analysed." >&2
    exit 1
fi

if [[ ! -s "$INSTANCE_SUMMARY" ]]; then
    echo "[ERROR] Instance summary was not created: $INSTANCE_SUMMARY" >&2
    exit 1
fi

echo "[STEP] Aggregating results across instance seeds"
"$PYTHON_BIN" aggregate_results.py \
    --input-csv "$INSTANCE_SUMMARY" \
    --output-csv "$CONFIGURATION_SUMMARY"

echo "[STEP] Running statistical tests"
"$PYTHON_BIN" run_statistical_tests.py \
    --input-csv "$INSTANCE_SUMMARY" \
    --output-csv "$STATISTICAL_TESTS" \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --confidence "$CONFIDENCE" \
    --random-seed "$STATISTICAL_SEED" \
    --alpha "$ALPHA"

echo "[STEP] Ranking candidate configurations"
"$PYTHON_BIN" select_candidates.py \
    --aggregate-csv "$CONFIGURATION_SUMMARY" \
    --tests-csv "$STATISTICAL_TESTS" \
    --output-csv "$BEST_CANDIDATES" \
    --solver-type "$SOLVER_TYPE" \
    --min-instances "$MIN_INSTANCES" \
    --alpha "$ALPHA"

echo "[STEP] Creating plots"
"$PYTHON_BIN" plot_quality_metrics.py \
    --input-csv "$CONFIGURATION_SUMMARY" \
    --output-dir "$PLOTS_DIR" \
    --solver-type "$SOLVER_TYPE" \
    --method "$METHOD" \
    --dpi "$DPI"

echo
echo "[DONE] Screening analysis completed"
echo "       Solver:             $SOLVER_TYPE"
echo "       Analysed entries:   $ANALYSED"
echo "       Skipped entries:    $SKIPPED"
echo "       Instance summary:   $INSTANCE_SUMMARY"
echo "       Aggregate summary:  $CONFIGURATION_SUMMARY"
echo "       Statistical tests:  $STATISTICAL_TESTS"
echo "       Candidate ranking:  $BEST_CANDIDATES"
echo "       Plots:              $PLOTS_DIR"
