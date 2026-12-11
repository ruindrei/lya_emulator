#!/bin/bash

#SBATCH --job-name=geff_one_excl
#SBATCH --output=%x-%j.out
#SBATCH --time=7-00:00:00
#SBATCH --account=gluscevi_339
#SBATCH --partition=oneweek
#SBATCH --mem=0
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=all
#SBATCH --mail-user=indrei@usc.edu
#SBATCH --chdir=/home1/indrei

module load usc
module load gsl

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun -n 1 -c "$SLURM_CPUS_PER_TASK" python -u compare_lyaemu_marg_one.py
