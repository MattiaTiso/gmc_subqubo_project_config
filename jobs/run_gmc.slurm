#!/bin/bash
#SBATCH --job-name=gmc_posiform
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/gmc_%j.out
#SBATCH --error=logs/gmc_%j.err

set -euo pipefail
source .venv/bin/activate
python run_gmc_cluster.py --config "${GMC_CONFIG:-configs/gmc_config_k8.json}"
