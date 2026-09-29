# GMC sub-QUBO project with JSON configurations

`gmc_input`  is the transport bundle for the GMC stage:

- `gmc_input.npz` contains both the symmetric QUBO matrix `Q` and `initial_solution`.
- `gmc_input.json` contains keys, checksums and experiment metadata.

## Commands

Local QUBO generation:

```bash
python prepare_instance_local.py --config configs/qubo_config.json
```

Cluster GMC, with explicit k-specific configuration (here example with k=8):

```bash
python run_gmc_cluster.py --config configs/gmc_config_k8.json
```

Local sub-QUBO construction:

```bash
python build_subqubos_local.py --config configs/subqubo_config_k8.json

```

Local sub-QUBO solver with DWave machine:
```bash
python solve_dwave.py --config configs/dwave_config_k8.json
```

The same scripts and Slurm job are reused. Only the JSON configuration changes.
Each stage copies the configuration actually used into its output directory.
