mkdir -p analysis
SUMMARY="analysis/quality_summary.csv"

for EXPERIMENT_ID in \
    posiform_n128_seed42_Advantage2_system4 \
    posiform_n256_seed42_Advantage2_system4 \
    posiform_n512_seed42_Advantage2_system4 \
    posiform_n1024_seed42_Advantage2_system4 \
    posiform_n2048_seed42_Advantage2_system4 
do
   

    for K in 2 4 8 16 32 64 128; do
        python analyze_baseline.py \
            --baseline-csv "baseline_tests/${EXPERIMENT_ID}/baseline_results.csv" \
            --experiment-id "${EXPERIMENT_ID}" \
            --k "${K}" \
            --method balanced \
            --method-results "experiments/${EXPERIMENT_ID}/dwave/k${K}/dwave_results.json" \
            --instance-arrays "experiments/${EXPERIMENT_ID}/qubo/instance_arrays.npz" \
            --summary-output "${SUMMARY}"
    done
done

python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots/all_sizes \
    --dpi 300