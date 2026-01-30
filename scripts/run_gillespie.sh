#!/bin/bash

source ~/.bashrc
conda activate binns


parent_dir="/work/users/s/m/smyersn/elston/projects/gillespie/data/cell_tracks/u_track/wound_healing"
output_dir="/work/users/s/m/smyersn/elston/projects/gillespie/data/simulations/u_track/wound_healing/constant_k"
m=("0.59")
b=("8750")

kmaxs=("2.5" "5" "10")

# Create directories for every combination of parameters
for kmax in "${kmaxs[@]}"; do
    # sbatch -J gillespie -N 1 -n 1 --cpus-per-task=128 --mem=32g -t 6:00:00 --output="./out/slurm-%j.out" --wrap="python run_gillespie.py $parent_dir $m $b $kmax $output_dir"
    sbatch -J gillespie -N 1 -n 1 --cpus-per-task=64 --mem=16g -t 1:00:00 --output="./out/slurm-%j.out" --wrap="python run_gillespie.py $parent_dir $m $b $kmax $output_dir"
done