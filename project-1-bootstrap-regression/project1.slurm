#!/usr/bin/env bash

#SBATCH --job-name=project1
#SBATCH --output=project1_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --time=01:00:00
#SBATCH --partition=short-40core-shared
#SBATCH --mem=8G

set -e

module load anaconda/3
module load gnu-parallel/6.0

source /gpfs/projects/AMS598/class2026/kai_li/project1_env/bin/activate

# Use one numerical-library thread per Python process so five parallel processes stay within the five CPUs requested from Slurm.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"
python project1.py
