EXPERIMENT_ID_=("posiform_n128_seed42_Advantage2_system4" "posiform_n256_seed42_Advantage2_system4")

for EXPERIMENT_ID in "${EXPERIMENT_ID_[@]}"; do
    if [[  "${EXPERIMENT_ID}" == *"n128"* ]]; then
        N=128
    elif [[  "${EXPERIMENT_ID}" == *"n256"* ]]; then
        N=256
    fi

    echo "Running baseline for experiment: $EXPERIMENT_ID"
    for K in 2 4 8 16 32 64 128; do
      python run_baseline.py \
            --template configs/subqubo_config_baseline.json \
            --experiment-id "${EXPERIMENT_ID}" \
            --n "${N}" \
            --k "${K}" \
            --topology Advantage2_system4 \
            --instance-seed 42 \
            --baseline-seed 42 \
            --n-runs 5 \
            --num-reads 100 \
            --annealing-time 20 \
            --overwrite \
            --stop-on-error
    done
done    