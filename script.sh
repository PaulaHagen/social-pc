#!/bin/bash -l
#SBATCH -J TRAIN_MODEL
#SBATCH -o ./out_train/out.%j
#SBATCH -e ./err_train/err.%j
#SBATCH -D ./
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1         # launch job on a single core
#SBATCH --cpus-per-task=16  #   on a shared node
#SBATCH --mem=10GB       # memory limit for the job
#SBATCH --time=1:00:00
set -euo pipefail
module purge
module load gcc/16 impi/2021.18
module load python-waterboa/2025.06

pip install "tensorboard>=2.20" "torch>=2.9"

# Set number of OMP threads to fit the number of available cpus, if applicable.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Run single-core program
srun python3 train.py