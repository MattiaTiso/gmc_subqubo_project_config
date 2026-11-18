# GMC SubQUBO Baseline Evaluation

This project evaluates whether **GMC clustering** produces better SubQUBO decompositions than **balanced random clustering**.

The workflow supports three solver backends:

- `dwave`: real D-Wave QPU;
- `neal`: local simulated annealing through `neal.SimulatedAnnealingSampler`;
- `exact`: local brute-force solution through `dimod.ExactSolver`, limited to SubQUBOs with at most 16 variables.

The comparison is always performed with the same backend on both sides:

```text
GMC + Neal  vs balanced random clustering + Neal
GMC + Exact vs balanced random clustering + Exact
GMC + QPU   vs balanced random clustering + QPU
```

Results produced by different backends must not be mixed in the same comparison.

All commands in this document assume that they are executed from the project root.

---

## 1. Workflow overview

### 1.1 Original QPU workflow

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
        +-----------------------------+
        |                             |
        v                             v
experiments/<experiment_id>/     experiments/<experiment_id>/
subqubo/k<k>/                    dwave/k<k>/
```

The `experiments/` directory contains the original problem, GMC decomposition, and real-QPU results only.

### 1.2 Classical screening workflow

The GMC SubQUBOs already built under `experiments/` are reused and solved with Neal or ExactSolver:

```text
experiments/<experiment_id>/subqubo/k<k>/
        |
        v
04_solve_gmc_screening.sh
        |
        +-----------------------------+
        |                             |
        v                             v
screening_tests/<experiment_id>/ screening_tests/<experiment_id>/
neal/gmc/k<k>/                  exact/gmc/k<k>/
```

Balanced random-clustering baselines are produced separately:

```text
baseline_job.sh
        |
        v
baseline_tests/<experiment_id>/
├── baseline_results_neal.csv
├── baseline_results_exact.csv
├── baseline_results_dwave.csv
├── neal/k<k>/
├── exact/k<k>/
└── dwave/k<k>/
```

### 1.3 Statistical-analysis workflow

```text
baseline results + matching GMC result
        |
        v
analyze_baseline.py
        |
        v
quality_by_instance.csv
        |
        +--------------------------+
        |                          |
        v                          v
aggregate_results.py     run_statistical_tests.py
        |                          |
        v                          v
quality_by_configuration.csv   statistical_tests.csv
        |                          |
        +------------+-------------+
                     |
                     v
             select_candidates.py
                     |
                     v
             best_candidates.csv
                     |
                     v
           plot_quality_metrics.py
```

---

## 2. Requirements

The project requires Python 3 and the Ocean-related packages used by the selected backend.

Install the analysis dependencies:

```bash
python -m pip install numpy pandas scipy matplotlib dimod dwave-neal
```

Install Neal and ExactSolver support:

```bash
python -m pip install dimod dwave-neal
```

Install the full Ocean SDK if needed:

```bash
python -m pip install dwave-ocean-sdk
```

The QPU workflow also requires valid D-Wave credentials and a configured Ocean environment.

Recommended validation:

```bash
python -m py_compile \
    solve_dwave.py \
    run_baseline.py \
    analyze_baseline.py \
    aggregate_results.py \
    run_statistical_tests.py \
    select_candidates.py \
    plot_quality_metrics.py

bash -n 01_generate_qubos.sh
bash -n 02_run_gmc.sh
bash -n 03_build_and_solve_subqubos.sh
bash -n 04_solve_gmc_screening.sh
bash -n baseline_job.sh
bash -n analysis_job.sh
```

---

## 3. Project structure

```text
.
├── configs/
│   ├── render_config.py
│   ├── gmc_config.json
│   ├── qubo_config.json
│   ├── subqubo_config.json
│   ├── subqubo_config_baseline.json
│   └── subqubo_config_screening.json
│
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
│
├── screening_tests/
│   └── <experiment_id>/
│       ├── neal/gmc/k<k>/
│       │   ├── solver_config.resolved.json
│       │   ├── solver_results.json
│       │   └── solver_solutions.npz
│       └── exact/gmc/k<k>/
│           ├── solver_config.resolved.json
│           ├── solver_results.json
│           └── solver_solutions.npz
│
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
│
├── analysis/
│   ├── neal/
│   │   ├── quality_by_instance.csv
│   │   ├── quality_by_configuration.csv
│   │   ├── statistical_tests.csv
│   │   ├── best_candidates.csv
│   │   └── plots/
│   ├── exact/
│   └── dwave/
│
├── solve_dwave.py
├── run_baseline.py
├── analyze_baseline.py
├── aggregate_results.py
├── run_statistical_tests.py
├── select_candidates.py
├── plot_quality_metrics.py
├── 01_generate_qubos.sh
├── 02_run_gmc.sh
├── 03_build_and_solve_subqubos.sh
├── 04_solve_gmc_screening.sh
├── baseline_job.sh
└── analysis_job.sh
```

---

## 4. Original QPU workflow

### 4.1 Generate planted Posiform/QUBO instances

Configure `01_generate_qubos.sh`, for example:

```bash
N_VALUES=(128 256)
INSTANCE_SEEDS=({42..51})
SOLVER="Advantage2_system4"
```

Run:

```bash
bash 01_generate_qubos.sh
```

Experiment IDs are generated as:

```text
posiform_n<N>_seed<INSTANCE_SEED>_<SOLVER>
```

Example:

```text
posiform_n128_seed42_Advantage2_system4
```

### 4.2 Run GMC

Configure the desired values of `k` in `02_run_gmc.sh`:

```bash
K_VALUES=(2 4 8 16 32 64 128)
```

Run locally:

```bash
EXECUTION_MODE=direct bash 02_run_gmc.sh
```

Or with Slurm:

```bash
EXECUTION_MODE=slurm bash 02_run_gmc.sh
```

Expected output:

```text
experiments/<experiment_id>/gmc/k<k>/clusters.json
```

### 4.3 Build and solve GMC SubQUBOs on the real QPU

`03_build_and_solve_subqubos.sh` remains dedicated to the real QPU.

Run:

```bash
bash 03_build_and_solve_subqubos.sh
```

Expected outputs:

```text
experiments/<experiment_id>/subqubo/k<k>/decomposition.json
experiments/<experiment_id>/subqubo/k<k>/subqubos.npz
experiments/<experiment_id>/dwave/k<k>/dwave_results.json
experiments/<experiment_id>/dwave/k<k>/dwave_solutions.npz
```

---

## 5. Solve GMC SubQUBOs during classical screening

The classical screening reuses the GMC decomposition under `experiments/` and writes only solver results under `screening_tests/`.

The relevant files are:

```text
configs/subqubo_config_screening.json
04_solve_gmc_screening.sh
```

### 5.1 Neal screening

Default parameters:

```bash
SOLVER_TYPE=neal
N_VALUES=(128)
INSTANCE_SEEDS=({42..51})
K_VALUES=(2 4 8 16 32 64 128)
NUM_READS=100
NUM_SWEEPS=1000
SAMPLER_SEED=42
```

Run:

```bash
SOLVER_TYPE=neal \
NUM_READS=100 \
NUM_SWEEPS=1000 \
SAMPLER_SEED=42 \
bash 04_solve_gmc_screening.sh
```

Outputs:

```text
screening_tests/<experiment_id>/neal/gmc/k<k>/solver_results.json
screening_tests/<experiment_id>/neal/gmc/k<k>/solver_solutions.npz
```

### 5.2 ExactSolver screening

ExactSolver is limited to:

```text
16 variables per SubQUBO
```

Run:

```bash
SOLVER_TYPE=exact \
EXACT_MAX_VARIABLES=16 \
bash 04_solve_gmc_screening.sh
```

Before starting ExactSolver, `solve_dwave.py` checks all SubQUBOs for the selected `k`.

- If every SubQUBO has at most 16 variables, all are solved exactly.
- If at least one SubQUBO exceeds 16 variables, the entire `k` configuration is skipped.
- Partial exact solutions are never produced.

For balanced `n=128` decompositions:

```text
k=2      approximately 64 variables: skipped
k=4      approximately 32 variables: skipped
k=8      16 variables: allowed
k=16      8 variables: allowed
k=32      4 variables: allowed
k=64      2 variables: allowed
k=128     1 variable: allowed
```

Outputs:

```text
screening_tests/<experiment_id>/exact/gmc/k<k>/solver_results.json
screening_tests/<experiment_id>/exact/gmc/k<k>/solver_solutions.npz
```

### 5.3 Resume or overwrite

Existing complete results are skipped by default.

To regenerate them:

```bash
OVERWRITE=1 SOLVER_TYPE=neal bash 04_solve_gmc_screening.sh
```

---

## 6. Generate balanced random baselines

`run_baseline.py` creates random balanced clusters for a fixed instance and `k`. For every run it:

1. generates a balanced random partition;
2. writes `clusters.json`;
3. builds the corresponding SubQUBOs;
4. solves them with the selected backend;
5. archives outputs with `_run_<id>`;
6. appends raw metrics to a backend-specific CSV.

Supported backends:

```text
dwave
neal
exact
```

### 6.1 Neal baseline example

```bash
python run_baseline.py \
    --template configs/subqubo_config_baseline.json \
    --experiment-id posiform_n128_seed42_Advantage2_system4 \
    --n 128 \
    --k 8 \
    --topology Advantage2_system4 \
    --instance-seed 42 \
    --baseline-seed 42 \
    --n-runs 10 \
    --solver-type neal \
    --num-reads 100 \
    --num-sweeps 1000 \
    --sampler-seed 42 \
    --stop-on-error
```

Output CSV:

```text
baseline_tests/<experiment_id>/baseline_results_neal.csv
```

### 6.2 Exact baseline example

```bash
python run_baseline.py \
    --template configs/subqubo_config_baseline.json \
    --experiment-id posiform_n128_seed42_Advantage2_system4 \
    --n 128 \
    --k 8 \
    --topology Advantage2_system4 \
    --instance-seed 42 \
    --baseline-seed 42 \
    --n-runs 5 \
    --solver-type exact \
    --exact-max-variables 16 \
    --stop-on-error
```

Output CSV:

```text
baseline_tests/<experiment_id>/baseline_results_exact.csv
```

### 6.3 Backend-specific outputs

```text
baseline_tests/<experiment_id>/neal/k<k>/
baseline_tests/<experiment_id>/exact/k<k>/
baseline_tests/<experiment_id>/dwave/k<k>/
```

The raw CSV records include:

```text
experiment_id
n
topology
instance_seed
baseline_seed
solver_type
num_reads
num_sweeps
sampler_seed
exact_max_variables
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

## 7. Statistical analysis

The analysis compares GMC with balanced random clustering using the same solver backend (`neal`, `exact`, or `dwave`). For each instance seed and `k`, the GMC result is compared with repeated random balanced decompositions.

Solution quality combines energetic and structural error:

```text
normalized_energy_gap = energy_gap / ||Q||_F
quality = normalized_energy_gap * normalized_hamming_distance
```

Lower quality is better. The relative GMC advantage is summarized by:

```text
quality_difference = random_quality_median - GMC_quality
quality_ratio = (GMC_quality + epsilon) / (random_quality_median + epsilon)
improvement_index = 100 * quality_difference / random_quality_median
```

GMC is favorable when `quality_difference > 0`, `quality_ratio < 1`, and `improvement_index > 0`.

Results are aggregated across independent instance seeds for each `(n, k, method, solver_type)`. The analysis summarizes absolute performance, variability between instances, the fraction of improved seeds, exact-solution rate, uncertainty, and paired statistical evidence. Wilcoxon signed-rank and sign tests are reported with Benjamini-Hochberg correction across the tested values of `k`.

The plots show how absolute performance and the GMC/random comparison change with `k` and with average SubQUBO size `n/k`. Quality, energy gap, and Hamming distance describe solution accuracy; improvement index and quality ratio describe the advantage over random clustering; fraction improved describes its consistency across instance seeds. Lines summarize behavior across seeds and bands show variability.

`select_candidates.py` combines effect size, consistency, uncertainty, statistical evidence, and exact-solution rate. Configurations are classified as `strong`, `promising`, `uncertain`, or `not_recommended`.

### 7.1 End-to-end timing

`analyze_timing.py` aggregates the cost of each decomposition method. The end-to-end time is defined as:

```text
T_e2e = T_gmc + T_balancing + T_build + T_qpu
```

where:

- `T_gmc` is `feature_generation_seconds + gmc_fit_wall_seconds` from `clusters.json`, and is zero for the random baseline;
- `T_balancing` and `T_build` come from the `timing` block of `decomposition.json`;
- `T_qpu` is the sum of the physical `qpu_access_time` values reported per SubQUBO, converted from microseconds to seconds.

Instance generation, solver selection, network latency, recombination, and evaluation are deliberately excluded: they are identical for both methods and would only add platform noise. The client wall-clock time is not used because it includes call and preparation overhead that is present in both methods.

The two methods are sampled differently, and the `run_semantics` column records which applies:

```text
gmc     -> solve_repetition       one clustering, N_SOLVE_RUNS independent solves
random  -> clustering_repetition  N_RUNS independent clusterings, one solve each
```

Because the balanced SubQUBO sizes are identical for both methods at a fixed `k`, the balancing, build, and QPU terms are effectively equal. The end-to-end difference therefore reduces to the marginal cost of GMC:

```text
T_e2e(GMC) - T_e2e(random) ~= T_gmc
```

Run:

```bash
python analyze_timing.py \
    --output-csv analysis/timing_by_configuration.csv \
    --solver-type dwave \
    --seed 52 --seed 72
```

The `--seed` filter restricts the output to the instance seeds that were actually executed on the QPU. Without it, every experiment under `experiments/` is included.

The output contains one row per `(experiment_id, k, method, solver_type)` with the median and interquartile range of `T_qpu` and `T_e2e`, plus the `gmc_fraction` and `qpu_fraction` shares. The `solver_name` and `topology` columns identify the hardware that produced each measurement, so results from different topologies are never mixed silently.

The two QPU seeds cover different hardware families and must not be treated as replicates:

```text
seed 52 -> Advantage_system6  -> pegasus
seed 72 -> Advantage2_system4 -> zephyr
```

To produce the Pareto plot of quality against end-to-end time:

```bash
python plot_quality_metrics.py \
    --input-csv analysis/dwave/quality_by_configuration.csv \
    --output-dir analysis/dwave/plots \
    --solver-type dwave \
    --timing-csv analysis/timing_by_configuration.csv
```

Timing fields are optional. Result files produced before the timers were introduced remain readable: `analyze_timing.py` falls back to summing `cluster_results[*].timing.qpu_access_time`, and reports `NaN` for the end-to-end time when `decomposition.json` has no `timing` block. Rebuild the SubQUBOs to populate it.

To rebuild the GMC SubQUBOs without submitting anything to the QPU:

```bash
BUILD_ONLY=1 INSTANCE_SEEDS_OVERRIDE="52 72" bash 03_build_and_solve_subqubos.sh
```

To rebuild the baseline decompositions from the archived `clusters_run_<id>.json` files, without re-running the solver:

```bash
python rebuild_baseline_timing.py \
    --experiment-id posiform_n128_seed52_Advantage2_system4 \
    --k 8
```

Both rebuilds are deterministic: the clusters, the SubQUBO matrices and the checksums are unchanged, so the archived QPU results remain valid.

---

## 8. Recommended screening strategy

### Stage 1: Neal screening

For example:

```text
n = 128
instance seeds = 42...51
random baselines = 10
k = 2, 4, 8, 16, 32, 64, 128
```

Run:

```bash
SOLVER_TYPE=neal bash 04_solve_gmc_screening.sh
SOLVER_TYPE=neal bash baseline_job.sh
MIN_INSTANCES=10 SOLVER_TYPE=neal bash analysis_job.sh
```

Use `best_candidates.csv` to select the most promising values of `k`.

### Stage 2: Exact confirmation

Select Neal candidates compatible with the 16-variable threshold. For `n=128`, this generally means:

```text
k >= 8
```

Run:

```bash
SOLVER_TYPE=exact EXACT_MAX_VARIABLES=16 bash 04_solve_gmc_screening.sh
SOLVER_TYPE=exact EXACT_MAX_VARIABLES=16 bash baseline_job.sh
MIN_INSTANCES=10 SOLVER_TYPE=exact bash analysis_job.sh
```

### Stage 3: QPU validation

When the QPU is available, validate only a small number of candidates:

- strongest candidate;
- intermediate candidate;
- unfavorable or control candidate.

---

## 9. Candidate acceptance guidelines

A convincing candidate should ideally show:

```text
quality_ratio_median < 1
fraction_improved >= 0.8
difference_ci_lower > 0
wilcoxon_p_adjusted_bh < 0.05
candidate_class = strong
```

It should also have:

- acceptable absolute quality;
- non-worsening energy gap;
- non-worsening Hamming distance;
- reasonably narrow IQR;
- confirmation across Neal and Exact when possible.

---

## 10. Producing balanced results from unbalanced GMC clusters

The original GMC output can contain clusters of different sizes. To compare the unbalanced decomposition with a balanced version derived from the same GMC result, preserve the unbalanced outputs before rebuilding the SubQUBOs.

1. Run GMC and the standard SubQUBO workflow for the unbalanced result:

```bash
bash 02_run_gmc.sh
bash 03_build_and_solve_subqubos.sh
```

2. Copy the complete experiment tree and preserve the original unbalanced result:

```bash
cp -r experiments experiments_bal
mv experiments experiments_unbal
mv experiments_bal experiments
```

After these commands, `experiments_unbal/` contains the original unbalanced result, while `experiments/` is the working copy used to generate the balanced result.

3. In `build_subqubos_local.py`, enable the balancing step:

```python
bal_clusters = balanced_clusters(clusters, len(Q))
```

Use `bal_clusters` instead of `clusters` in the subsequent SubQUBO construction.

4. Ensure that rebuilding is enabled:

```bash
OVERWRITE_SUBQUBO=1
OVERWRITE_DWAVE=1
```

5. Rebuild and solve the SubQUBOs:

```bash
bash 03_build_and_solve_subqubos.sh
```

At the end:

```text
experiments/         balanced GMC-derived results
experiments_unbal/   original unbalanced GMC results
```

When analyzing the two variants, identify them explicitly with `--method balanced` and `--method unbalanced` so both can coexist in the cumulative analysis without overwriting each other.

---

## 11. Reproducibility checklist

Preserve for every reported experiment:

- `experiment_id`;
- QUBO size `n`;
- topology;
- instance seed;
- initial-solution seed;
- tested values of `k`;
- GMC configuration;
- `solver_type`;
- Neal `num_reads`, `num_sweeps`, and seed;
- ExactSolver variable limit;
- QPU `num_reads` and `annealing_time`;
- baseline seed;
- number of baseline runs;
- resolved configuration files;
- raw solver-result JSON files;
- instance-level CSV;
- configuration-level CSV;
- statistical-test CSV;
- candidate-ranking CSV;
- timing CSV (`timing_by_configuration.csv`);
- number of solve repetitions per clustering (`N_SOLVE_RUNS`).

---

## 12. Main commands

Generate instances:

```bash
bash 01_generate_qubos.sh
```

Run GMC:

```bash
EXECUTION_MODE=slurm bash 02_run_gmc.sh
```

Build and solve original GMC SubQUBOs on the QPU:

```bash
bash 03_build_and_solve_subqubos.sh
```

Solve existing GMC SubQUBOs with Neal:

```bash
SOLVER_TYPE=neal bash 04_solve_gmc_screening.sh
```

Solve compatible GMC SubQUBOs exactly:

```bash
SOLVER_TYPE=exact EXACT_MAX_VARIABLES=16 bash 04_solve_gmc_screening.sh
```

Generate balanced random baselines:

```bash
SOLVER_TYPE=neal bash baseline_job.sh
```

Analyze and rank candidates:

```bash
SOLVER_TYPE=neal MIN_INSTANCES=10 bash analysis_job.sh
```

Aggregate end-to-end timing:

```bash
python analyze_timing.py --output-csv analysis/timing_by_configuration.csv --solver-type dwave
```

Display script options:

```bash
python run_baseline.py --help
python analyze_baseline.py --help
python aggregate_results.py --help
python run_statistical_tests.py --help
python select_candidates.py --help
python plot_quality_metrics.py --help
python analyze_timing.py --help
```
