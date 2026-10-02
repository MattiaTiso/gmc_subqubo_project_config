#!/usr/bin/env bash

#SBATCH --job-name=${JOB_NAME}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --partition=boost_usr_prod
#SBATCH --output=logs/jobs_outerr/${JOB_NAME}_%j.out
#SBATCH --error=logs/jobs_outerr/${JOB_NAME}_%j.err
#SBATCH --gres=gpu:1
#SBATCH --qos=normal
#SBATCH --account=IscrC_HGQP

#set -euo pipefail


# ============================================================
# FIXED CLUSTER PATHS
# ============================================================

GMC_PROJECT_DIR="/leonardo/home/userexternal/mtiso000/spectral_qubo_partition"

SUBQUBO_PROJECT_DIR="/leonardo/home/userexternal/mtiso000/gmc_subqubo_project_config"


# ============================================================
# CHECK EXPORTED CONFIGURATION
# ============================================================

: "${GMC_CONFIG:?GMC_CONFIG was not exported by 02_run_gmc.sh}"

if [[ ! -f "$GMC_CONFIG" ]]; then
    echo "GMC configuration not found: $GMC_CONFIG" >&2
    exit 1
fi


# ============================================================
# CLUSTER ENVIRONMENT
# ============================================================

module purge
module load cuda/12.6

source "${GMC_PROJECT_DIR}/qvenv/bin/activate"

cd "$SUBQUBO_PROJECT_DIR"


# ============================================================
# DIAGNOSTIC INFORMATION
# ============================================================

echo "============================================================"
echo "SLURM job ID: ${SLURM_JOB_ID:-unknown}"
echo "SLURM job name: ${SLURM_JOB_NAME:-unknown}"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(command -v python)"
echo "GMC configuration: $GMC_CONFIG"
echo "CUDA visible devices: ${CUDA_VISIBLE_DEVICES:-not-set}"
echo "============================================================"


# ============================================================
# RUN GMC
# ============================================================

python run_gmc_cluster.py \
    --config "$GMC_CONFIG"