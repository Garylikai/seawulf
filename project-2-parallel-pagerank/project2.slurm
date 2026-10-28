#!/usr/bin/env bash

#SBATCH --job-name=project2
#SBATCH --output=project2_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=6
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --partition=short-40core-shared
#SBATCH --mem=16G

set -e

module purge
module load slurm  # restore Slurm commands, including srun, after purging modules
module load mpi4py/latest

# Use one numerical-library thread per MPI process to stay within six CPUs.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"

# -u prints promptly; -m mpi4py stops all processes if one has an unhandled error.
mpirun -np "$SLURM_NTASKS" python -u -m mpi4py project2.py
