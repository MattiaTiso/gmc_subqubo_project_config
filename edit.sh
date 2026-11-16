N_=(128 256 512 1024)
K_=(2 4 8 16 32 64 128)
SEEDS=({43..51})
for N in "${N_[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        for K in "${K_[@]}"; do
            BASELINE="baseline_tests/posiform_n${N}_seed${SEED}_Advantage2_system4/neal/k${K}"
            cd "$BASELINE" || { echo "[ERROR] Failed to change directory to $BASELINE"; exit 1; }
            for run in $(seq 5 9); do
                rm -rf dwave_results_run_${run}.json
                rm -rf dwave_solutions_run_${run}.npz
            done
            cd - || { echo "[ERROR] Failed to return to previous directory"; exit 1; }
        done
    done
done               
