# GMC SubQUBO Baseline Evaluation

This document describes how to:

1. generate planted Posiform/QUBO instances;
2. run GMC clustering for several values of `k`;
3. build and solve the resulting SubQUBOs on D-Wave;
4. generate balanced random-clustering baselines;
5. compute quality, improvement index, and percentile;
6. store cumulative CSV results;
7. generate plots as a function of `k`.

The workflow assumes that commands are executed from the project root.

---

## 1. Workflow overview

```text
01_generate_qubos.sh
        |
        v
experiments/<experiment_id>/qubo/
        |
        v
02_run_gmc.sh
        |
        v
experiments/<experiment_id>/gmc/k<k>/clusters.json
        |
        v
03_build_and_solve_subqubos.sh
        |
        v
experiments/<experiment_id>/subqubo/k<k>/
experiments/<experiment_id>/dwave/k<k>/
        |
        +-----------------------------+
        |                             |
        v                             v
run_baseline.py               original method results
        |                             |
        v                             |
baseline_results.csv                  |
        |                             |
        +-------------+---------------+
                      |
                      v
             analyze_baseline.py
                      |
                      v
             quality_summary.csv
                      |
                      v
          plot_quality_metrics.py
```

The original QUBO data remain under `experiments/`. Random baseline outputs are stored separately under `baseline_tests/`.

---

## 2. Requirements

The scripts require Python 3 and the packages used by the project. The analysis and plotting steps require at least:

```bash
python -m pip install numpy matplotlib
```

The D-Wave solving step also requires the configured Ocean environment and valid D-Wave credentials.

Recommended validation before running an experiment:

```bash
python -m py_compile \
    run_baseline.py \
    analyze_baseline.py \
    plot_quality_metrics.py

bash -n 01_generate_qubos.sh
bash -n 02_run_gmc.sh
bash -n 03_build_and_solve_subqubos.sh
```

---

## 3. Expected project structure

A typical project layout is:

```text
.
├── configs/
│   ├── render_config.py
│   ├── gmc_config.json
│   ├── qubo_config.json
│   ├── subqubo_config.json
│   ├── subqubo_config_baseline.json
│   └── subqubo_config_screening.json
├── experiments/
│   └── <experiment_id>/
│       ├── qubo/
│       │   ├── instance.json
│       │   ├── instance_arrays.npz
│       │   ├── gmc_input.json
│       │   └── gmc_input.npz
│       ├── gmc/
│       │   └── k<k>/clusters.json
│       ├── subqubo/
│       │   └── k<k>/
│       │       ├── decomposition.json
│       │       └── subqubos.npz
│       └── dwave/
│           └── k<k>/
│               ├── dwave_results.json
│               └── dwave_solutions.npz
├── screening_tests/
│   └── <experiment_id>/
│       ├── neal/
│       │   └── gmc/k<k>/
│       │       ├── solver_config.resolved.json
│       │       ├── solver_results.json
│       │       └── solver_solutions.npz
│       └── exact/
│           └── gmc/k<k>/
│               ├── solver_config.resolved.json
│               ├── solver_results.json
│               └── solver_solutions.npz
├── baseline_tests/
│   └── <experiment_id>/
│       ├── baseline_results_neal.csv
│       ├── baseline_results_exact.csv
│       ├── baseline_results_dwave.csv
│       ├── gmc/
│       ├── subqubo/
│       ├── neal/
│       ├── exact/
│       ├── dwave/
│       └── logs/
├── analysis/
│   ├── neal/
│   ├── exact/
│   └── dwave/
├── requirements.txt
├── run_baseline.py
├── analyze_baseline.py
├── aggregate_results.py
├── run_statistical_tests.py
├── select_candidates.py
├── plot_quality_metrics.py
├── build_subqubos_local.py
├── solve_dwave.py
├── 01_generate_qubos.sh
├── 02_run_gmc.sh
├── 03_build_and_solve_subqubos.sh
├── 04_solve_gmc_screening.sh
├── baseline_job.sh
└── analysis_job.sh
```

The directories have distinct roles:

- `experiments/` stores the original QUBO, GMC decomposition, and real-QPU results;
- `screening_tests/` stores GMC results produced locally with Neal or ExactSolver;
- `baseline_tests/` stores balanced-random baseline runs for each solver;
- `analysis/` stores aggregated metrics, statistical tests, candidate rankings, and plots.

---

## 4. Standard `01` -> `02` -> `03` workflow

### 4.1 Generate Posiform/QUBO instances

The first stage is implemented by `01_generate_qubos.sh`. It renders one QUBO configuration for every combination of `N_VALUES` and `INSTANCE_SEEDS`, then calls `prepare_instance_local.py`.

The main user parameters are defined at the beginning of the script:

```bash
N_VALUES=(128 256 512 1024 2048)
INSTANCE_SEEDS=(42)
SOLVER="Advantage2_system4"
INITIAL_SEED_OFFSET=10000
UNIQUENESS_CHECK_INTERVAL=100
PYTHON_BIN="${PYTHON_BIN:-python}"
OVERWRITE="${OVERWRITE:-0}"
```

The experiment identifier is generated automatically as:

```text
posiform_n<N>_seed<INSTANCE_SEED>_<SOLVER_SAFE>
```

For example:

```text
posiform_n128_seed42_Advantage2_system4
```

The initial-solution seed is computed as:

```text
INITIAL_SEED = INSTANCE_SEED + INITIAL_SEED_OFFSET
```

With the default values, instance seed `42` produces initial seed `10042`.

Run the generation stage with:

```bash
bash 01_generate_qubos.sh
```

For each experiment, the script:

1. creates `experiments/<experiment_id>/qubo/`;
2. renders `configs/qubo_config.json` through `configs/render_config.py`;
3. writes `qubo_config.resolved.json` in the experiment directory;
4. runs `prepare_instance_local.py` with the resolved configuration;
5. writes the command output to `logs/<experiment_id>_qubo.log`.

The generated instance must contain at least:

```text
experiments/<experiment_id>/qubo/instance.json
experiments/<experiment_id>/qubo/instance_arrays.npz
```

Depending on the instance-preparation configuration, the same directory may also contain GMC input files such as:

```text
experiments/<experiment_id>/qubo/gmc_input.json
experiments/<experiment_id>/qubo/gmc_input.npz
```

By default, an existing instance is skipped when `instance.json` is already present:

```text
[SKIP] <experiment_id> already exists
```

To regenerate existing instances, set `OVERWRITE=1`:

```bash
OVERWRITE=1 bash 01_generate_qubos.sh
```

To use a specific Python interpreter or virtual environment:

```bash
PYTHON_BIN=".venv/bin/python" bash 01_generate_qubos.sh
```

To validate the shell syntax without running the generation:

```bash
bash -n 01_generate_qubos.sh
```

To trace every executed command:

```bash
bash -x 01_generate_qubos.sh 2>&1 | tee logs/01_generate_qubo_debug.log
```

### 4.2 Run GMC for multiple `k` values

Set the desired values in `02_run_gmc.sh`, for example:

```bash
K_VALUES=(2 4 8 16)
```

For local execution:

```bash
EXECUTION_MODE=direct bash 02_run_gmc.sh
```

For Slurm execution:

```bash
EXECUTION_MODE=slurm bash 02_run_gmc.sh
```

The expected GMC output for each `k` is:

```text
experiments/<experiment_id>/gmc/k<k>/clusters.json
```

Examples:

```text
experiments/posiform_n128_seed42_Advantage2_system4/gmc/k2/clusters.json
experiments/posiform_n128_seed42_Advantage2_system4/gmc/k4/clusters.json
experiments/posiform_n128_seed42_Advantage2_system4/gmc/k8/clusters.json
```

To inspect a failure locally:

```bash
bash -x 02_run_gmc.sh 2>&1 | tee logs/02_run_gmc_debug.log
```

### 4.3 Build and solve SubQUBOs

Set the same `K_VALUES` in `03_build_and_solve_subqubos.sh`:

```bash
K_VALUES=(2 4 8 16)
NUM_READS=1000
ANNEALING_TIME=20
```

Run:

```bash
bash 03_build_and_solve_subqubos.sh
```

The expected outputs are:

```text
experiments/<experiment_id>/subqubo/k<k>/decomposition.json
experiments/<experiment_id>/subqubo/k<k>/subqubos.npz
experiments/<experiment_id>/dwave/k<k>/dwave_results.json
experiments/<experiment_id>/dwave/k<k>/dwave_solutions.npz
```

For detailed debugging:

```bash
bash -x 03_build_and_solve_subqubos.sh \
    2>&1 | tee logs/03_build_and_solve_debug.log
```

Then inspect the final lines:

```bash
tail -n 80 logs/03_build_and_solve_debug.log
```

---

## 5. Generate balanced random baselines

`run_baseline.py` creates random balanced clusters for a fixed instance and a fixed value of `k`. For each random run, it:

1. renders the baseline configuration;
2. writes `clusters.json` with the instance checksums;
3. calls `build_subqubos_local.py`;
4. calls `solve_dwave.py`;
5. archives each output using `_run_<id>`;
6. appends the raw metrics to `baseline_results.csv`.

### 5.1 Baseline configuration template

The template should read the instance from `experiments` and save baseline outputs under `baseline_tests`:

```json
{
  "experiment": {
    "id": "__EXPERIMENT_ID__"
  },
  "instance": {
    "directory": "experiments/__EXPERIMENT_ID__/qubo",
    "metadata_file": "instance.json",
    "arrays_file": "instance_arrays.npz"
  },
  "clustering": {
    "directory": "baseline_tests/__EXPERIMENT_ID__/gmc/k__K__",
    "clusters_file": "clusters.json"
  },
  "subqubo_output": {
    "directory": "baseline_tests/__EXPERIMENT_ID__/subqubo/k__K__",
    "metadata_file": "decomposition.json",
    "arrays_file": "subqubos.npz"
  },
  "dwave": {
    "sampling_parameters": {
      "num_reads": __NUM_READS__,
      "annealing_time": __ANNEALING_TIME__,
      "answer_mode": "histogram",
      "auto_scale": true
    }
  },
  "dwave_output": {
    "directory": "baseline_tests/__EXPERIMENT_ID__/dwave/k__K__",
    "metadata_file": "dwave_results.json",
    "arrays_file": "dwave_solutions.npz"
  }
}
```

### 5.2 Run five random baselines

Example for `n=128`, `k=8`:

```bash
python run_baseline.py \
    --template configs/subqubo_config_baseline.json \
    --experiment-id posiform_n128_seed42_Advantage2_system4 \
    --n 128 \
    --k 8 \
    --topology Advantage2_system4 \
    --instance-seed 42 \
    --baseline-seed 1234 \
    --n-runs 5 \
    --num-reads 1000 \
    --annealing-time 20
```

For an inexpensive integration test, use one run and fewer reads:

```bash
python run_baseline.py \
    --template configs/subqubo_config_baseline.json \
    --experiment-id posiform_n128_seed42_Advantage2_system4 \
    --n 128 \
    --k 8 \
    --topology Advantage2_system4 \
    --instance-seed 42 \
    --baseline-seed 1234 \
    --n-runs 1 \
    --num-reads 100 \
    --annealing-time 20 \
    --stop-on-error \
    --verbose
```

Repeat the command for each tested value of `k`.

> [!IMPORTANT]
> `baseline_results.csv` may contain several values of `k`. The analysis script filters rows by both `experiment_id` and `k`.

### 5.3 Baseline outputs

After five runs, the baseline directories contain files such as:

```text
clusters_run_0.json
clusters_run_1.json
...
decomposition_run_0.json
subqubos_run_0.npz
dwave_results_run_0.json
dwave_solutions_run_0.npz
```

The raw CSV contains one row per random run, including:

```text
experiment_id
n
topology
instance_seed
baseline_seed
run_id
cluster_seed
k
cluster_sizes
energy_gap
normalized_hamming_distance
status
error
```

---

## 6. Quality metrics and CSV analysis

`analyze_baseline.py` compares one method result against the random balanced baseline having the same `experiment_id` and `k`.

### 6.1 Quality

The normalized energy gap is:

```text
normalized_energy_gap = energy_gap / ||Q||_F
```

The quality error is:

```text
quality = normalized_energy_gap * normalized_hamming_distance
```

Lower values are better. A quality of zero corresponds to the planted optimum under the unique-solution assumption.

### 6.2 Improvement index

The random baseline is the median random quality:

```text
baseline_quality = median(random_qualities)
```

The improvement index is:

```text
I = 100 * (baseline_quality - method_quality) / baseline_quality
```

Interpretation:

- `I > 0`: the method improves over the median random baseline;
- `I = 0`: the method matches the median random baseline;
- `I < 0`: the method is worse than the median random baseline;
- `I = 100`: the method quality is zero.

### 6.3 Percentile

The percentile is:

```text
P = 100 * count(random_quality >= method_quality) / number_of_random_runs
```

For five random runs, the possible values are:

```text
0, 20, 40, 60, 80, 100
```

### 6.4 Analyze a balanced result

```bash
python analyze_baseline.py \
    --baseline-csv baseline_tests/posiform_n128_seed42_Advantage2_system4/baseline_results.csv \
    --experiment-id posiform_n128_seed42_Advantage2_system4 \
    --k 8 \
    --method balanced \
    --method-results experiments/posiform_n128_seed42_Advantage2_system4/dwave/k8/dwave_results.json \
    --instance-arrays experiments/posiform_n128_seed42_Advantage2_system4/qubo/instance_arrays.npz \
    --summary-output analysis/quality_summary.csv
```

### 6.5 Analyze an unbalanced result

```bash
python analyze_baseline.py \
    --baseline-csv baseline_tests/posiform_n128_seed42_Advantage2_system4/baseline_results.csv \
    --experiment-id posiform_n128_seed42_Advantage2_system4 \
    --k 8 \
    --method unbalanced \
    --method-results experiments/posiform_n128_seed42_Advantage2_system4/dwave_unbalanced/k8/dwave_results.json \
    --instance-arrays experiments/posiform_n128_seed42_Advantage2_system4/qubo/instance_arrays.npz \
    --summary-output analysis/quality_summary.csv
```

Adjust the unbalanced result path to the actual project layout.

### 6.6 Cumulative summary behavior

`quality_summary.csv` uses the following unique key:

```text
(experiment_id, k, method)
```

Therefore:

- a new `k` is appended;
- `balanced` and `unbalanced` can coexist for the same `k`;
- rerunning the same `(experiment_id, k, method)` replaces only that row;
- results for other values of `k`, methods, or experiments are preserved.

The summary includes:

```text
experiment_id
n
k
method
topology
instance_seed
method_quality
method_energy_gap
method_normalized_hamming_distance
random_quality_mean
random_quality_median
random_quality_std
random_quality_min
random_quality_max
improvement_index
percentile
n_random_runs
frobenius_norm
gap_normalization
```

> [!TIP]
> Use the same `--summary-output` path for all experiments and values of `k` if you want a single CSV for cross-size plots.

---

## 7. Plot the cumulative results

`plot_quality_metrics.py` generates four independent plots:

```text
quality_vs_k.png
energy_gap_vs_k.png
hamming_distance_vs_k.png
improvement_index_vs_k.png
```

Each curve represents a pair `(n, method)`:

- color identifies `n`;
- a solid line with circles identifies `balanced`;
- a dashed line with squares identifies `unbalanced`.

### 7.1 Plot all available data

```bash
python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots
```

### 7.2 Plot only balanced results

```bash
python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots/balanced \
    --method balanced
```

### 7.3 Plot both methods explicitly

```bash
python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots/comparison \
    --method balanced \
    --method unbalanced
```

### 7.4 Plot selected experiments

```bash
python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots/selected \
    --experiment-id posiform_n128_seed42_Advantage2_system4 \
    --experiment-id posiform_n256_seed42_Advantage2_system4
```

### 7.5 Export publication-friendly files

PDF:

```bash
python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots/pdf \
    --format pdf
```

SVG:

```bash
python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots/svg \
    --format svg
```

High-resolution PNG:

```bash
python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots/png \
    --format png \
    --dpi 300
```

---

## 8. Complete practical example

The following example assumes:

```text
n = 128
seed = 42
topology = Advantage2_system4
k = 2, 4, 8
method = balanced and unbalanced
```

### Step 1: generate the instance

```bash
bash 01_generate_qubos.sh
```

### Step 2: run GMC

Configure:

```bash
K_VALUES=(2 4 8)
```

Then run:

```bash
EXECUTION_MODE=slurm bash 02_run_gmc.sh
```

### Step 3: build and solve the original SubQUBOs

```bash
bash 03_build_and_solve_subqubos.sh
```

### Step 4: generate random baselines

```bash
EXPERIMENT_ID="posiform_n128_seed42_Advantage2_system4"

for K in 2 4 8; do
    python run_baseline.py \
        --template configs/subqubo_config_baseline.json \
        --experiment-id "${EXPERIMENT_ID}" \
        --n 128 \
        --k "${K}" \
        --topology Advantage2_system4 \
        --instance-seed 42 \
        --baseline-seed 1234 \
        --n-runs 5 \
        --num-reads 1000 \
        --annealing-time 20
done
```

### Step 5: analyze balanced results

```bash
mkdir -p analysis
EXPERIMENT_ID="posiform_n128_seed42_Advantage2_system4"

for K in 2 4 8; do
    python analyze_baseline.py \
        --baseline-csv "baseline_tests/${EXPERIMENT_ID}/baseline_results.csv" \
        --experiment-id "${EXPERIMENT_ID}" \
        --k "${K}" \
        --method balanced \
        --method-results "experiments/${EXPERIMENT_ID}/dwave/k${K}/dwave_results.json" \
        --instance-arrays "experiments/${EXPERIMENT_ID}/qubo/instance_arrays.npz" \
        --summary-output analysis/quality_summary.csv
done
```

### Step 6: analyze unbalanced results

Use the actual unbalanced output path used by the project:

```bash
EXPERIMENT_ID="posiform_n128_seed42_Advantage2_system4"

for K in 2 4 8; do
    python analyze_baseline.py \
        --baseline-csv "baseline_tests/${EXPERIMENT_ID}/baseline_results.csv" \
        --experiment-id "${EXPERIMENT_ID}" \
        --k "${K}" \
        --method unbalanced \
        --method-results "experiments/${EXPERIMENT_ID}/dwave_unbalanced/k${K}/dwave_results.json" \
        --instance-arrays "experiments/${EXPERIMENT_ID}/qubo/instance_arrays.npz" \
        --summary-output analysis/quality_summary.csv
done
```

### Step 7: generate the plots

```bash
python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots \
    --dpi 300
```

---

## 9. Multi-size analysis

To compare several QUBO sizes, write all analyses to the same summary CSV.

Example:

```bash
SUMMARY="analysis/quality_summary.csv"

for EXPERIMENT_ID in \
    posiform_n128_seed42_Advantage2_system4 \
    posiform_n256_seed42_Advantage2_system4
do
    if [[ "${EXPERIMENT_ID}" == *"n128"* ]]; then
        N=128
    else
        N=256
    fi

    for K in 2 4 8 16; do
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
```

Then plot all sizes:

```bash
python plot_quality_metrics.py \
    --input-csv analysis/quality_summary.csv \
    --output-dir analysis/plots/all_sizes \
    --dpi 300
```

The plots will contain one curve per `(n, method)` pair.

---



## 10. Reproducibility recommendations

For every reported experiment, preserve:

- `experiment_id`;
- QUBO size `n`;
- topology;
- planted-instance seed;
- tested `k` values;
- GMC configuration;
- D-Wave `num_reads`;
- D-Wave `annealing_time`;
- baseline seed;
- number of random baseline runs;
- the resolved configuration files;
- raw D-Wave result JSON files;
- the cumulative analysis CSV.

---

## 11. Main commands reference

Generate Posiform/QUBO instances:

```bash
bash 01_generate_qubos.sh
```

Run GMC:

```bash
EXECUTION_MODE=slurm bash 02_run_gmc.sh
```

Build and solve SubQUBOs:

```bash
bash 03_build_and_solve_subqubos.sh
```

Generate random baselines:

```bash
python run_baseline.py --help
```

Analyze quality:

```bash
python analyze_baseline.py --help
```

Generate plots:

```bash
python plot_quality_metrics.py --help
```
---

## 12. Practical Tip to execute a balanced Test

Here we explain how to get comparable balanced results to the unbalanced ones. Follow these steps:

Firstly, execute an unbalanced test. Name the corresponding output directory with ```experiments ```. Make another directory named ```experiments_bal ```.

Execute 
```bash
bash 02_run_gmc.sh
```
and 
```bash
bash 03_build_and_solve_subqubos.sh
```

Copy all files and subdirectories of ```experiments``` in ```experiments_bal ```:
```bash
cp -r experiments/* experiments_bal/
```
Rename the folder ```experiments ``` with ```experiments_unbal ``` and the ```experiments_bal ``` with ```experiments```

Be sure that  ```OVERWRITE_SUBQUBO```  and ```OVERWRITE_DWAVE``` are set to be ```1```

Go to ```build_subqubos_local.py``` and uncomment the line 
```bash
 bal_clusters=balanced_clusters(clusters, len(Q))
```
In the next lines of the code, replace any istance of ```clusters ``` with ```bal_clusters```

Execute 
```bash
bash 03_build_and_solve_subqubos.sh
```
Now, in the ```experiments``` folder we have the balanced results, and in ```experiments_unbal``` the unbalanced ones.