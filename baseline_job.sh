INSTANCE_SEEDS=(71)
SOLVER_TYPE=neal
NUM_READS=100
NUM_SWEEPS=500
SAMPLER_SEED=2
EXACT_MAX_VARIABLES=16

for INSTANCE_SEED in "${INSTANCE_SEEDS[@]}"; do

    EXPERIMENT_ID_=(
        #"posiform_n512_seed${INSTANCE_SEED}_Advantage2_system4"
        "posiform_n1024_seed${INSTANCE_SEED}_Advantage2_system4"
        #"posiform_n2048_seed${INSTANCE_SEED}_Advantage2_system4"
        #"posiform_n128_seed${INSTANCE_SEED}_Advantage2_system4"
        #"posiform_n256_seed${INSTANCE_SEED}_Advantage2_system4"
    )

    for EXPERIMENT_ID in "${EXPERIMENT_ID_[@]}"; do
        if [[ "${EXPERIMENT_ID}" == *"n128"* ]]; then
            N=128
    #        K=8 
        elif [[ "${EXPERIMENT_ID}" == *"n256"* ]]; then
            N=256
    #        K=16
        elif [[ "${EXPERIMENT_ID}" == *"n512"* ]]; then
            N=512
    #        K=32
        elif [[ "${EXPERIMENT_ID}" == *"n1024"* ]]; then
            N=1024
    #        K=64
        elif [[ "${EXPERIMENT_ID}" == *"n2048"* ]]; then
            N=2048
    #        K=128
       fi

        echo "Running baseline for experiment: $EXPERIMENT_ID"

        for K in 2 4 8 16 32 64 128; do
            if [[ "${SOLVER_TYPE}" == "exact" && $(((N + K - 1) / K)) -gt "${EXACT_MAX_VARIABLES}" ]]; then
                echo "[SKIP] exact backend: n=${N}, k=${K} exceeds ${EXACT_MAX_VARIABLES} variables per balanced SubQUBO"
                continue
            fi
            python run_baseline.py \
                --template configs/subqubo_config_baseline.json \
                --experiment-id "${EXPERIMENT_ID}" \
                --n "${N}" \
                --k "${K}" \
                --topology Advantage2_system4 \
                --instance-seed "${INSTANCE_SEED}" \
                --baseline-seed 52 \
                --n-runs 10 \
                --solver-type "${SOLVER_TYPE}" \
                --num-reads "${NUM_READS}" \
                --num-sweeps "${NUM_SWEEPS}" \
                --sampler-seed "${SAMPLER_SEED}" \
                --exact-max-variables "${EXACT_MAX_VARIABLES}" \
                --stop-on-error \
                --overwrite \
                --rerun \
                
        done        
    done
done