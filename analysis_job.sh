#!/usr/bin/env bash
#set -euo pipefail

mkdir -p analysis/plots

INSTANCE_SUMMARY="analysis/quality_by_instance.csv"
CONFIGURATION_SUMMARY="analysis/quality_by_configuration.csv"
STATISTICAL_TESTS="analysis/statistical_tests.csv"
INSTANCE_SEEDS=({42..51})

for INSTANCE_SEED in "${INSTANCE_SEEDS[@]}"; do
    EXPERIMENT_ID_=(
        "posiform_n512_seed${INSTANCE_SEED}_Advantage2_system4"
        "posiform_n1024_seed${INSTANCE_SEED}_Advantage2_system4"
        "posiform_n2048_seed${INSTANCE_SEED}_Advantage2_system4"
    )

    for EXPERIMENT_ID in "${EXPERIMENT_ID_[@]}"; do
        for K in 2 4 8 16 32 64 128; do
            python analyze_baseline.py \
                --baseline-csv "baseline_tests/${EXPERIMENT_ID}/baseline_results.csv" \
                --experiment-id "${EXPERIMENT_ID}" \
                --k "${K}" \
                --method balanced \
                --method-results "experiments/${EXPERIMENT_ID}/dwave/k${K}/dwave_results.json" \
                --instance-arrays "experiments/${EXPERIMENT_ID}/qubo/instance_arrays.npz" \
                --summary-output "${INSTANCE_SUMMARY}"
        done
    done
done

python aggregate_results.py \
    --input-csv "${INSTANCE_SUMMARY}" \
    --output-csv "${CONFIGURATION_SUMMARY}"

python run_statistical_tests.py \
    --input-csv "${INSTANCE_SUMMARY}" \
    --output-csv "${STATISTICAL_TESTS}" \
    --bootstrap-samples 10000 \
    --confidence 0.95 \
    --random-seed 12345 \
    --alpha 0.05

python plot_quality_metrics.py \
    --input-csv "${CONFIGURATION_SUMMARY}" \
    --output-dir analysis/plots \
    --method balanced \
    --dpi 300
