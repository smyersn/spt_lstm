#!/bin/bash

#SBATCH -J gillespie_simulations
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=128
#SBATCH --mem=800g
#SBATCH -t 7-00:00:00
#SBATCH --output=out/run_gillespie.out

source ~/.bashrc
conda activate binns

python run_gillespie.py