#!/bin/bash

#SBATCH -J gillespie_simulations
#SBATCH -p general
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --cpus-per-task=32
#SBATCH --mem=40g
#SBATCH -t 24:00:00
#SBATCH --output=gillespie_progress.out

source ~/.bashrc
conda activate binns

# python run_gillespie.py
python run_gillespie.py