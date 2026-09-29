#!/usr/bin/env bash
#SBATCH --job-name=subqubo_gmc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --partition=boost_usr_prod
#SBATCH --output=logs/jobs_outerr/subqubo_gmc_%j.out
#SBATCH --error=logs/jobs_outerr/subqubo_gmc_%j.err
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --account=IscrC_HGQP

set -euo pipefail

module purge
module load cuda/12.6

PROJECT_DIR="/leonardo/home/userexternal/mtiso000/spectral_qubo_partition"
source "${PROJECT_DIR}/qvenv/bin/activate"
cd "/leonardo/home/userexternal/mtiso000/gmc_subqubo_project_config"

python run_gmc_cluster.py --config "${GMC_CONFIG:-configs/gmc_config_k8.json}"
