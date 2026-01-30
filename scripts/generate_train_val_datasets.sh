#!/bin/bash

source ~/.bashrc
conda activate binns

parent_dir="/work/users/s/m/smyersn/elston/projects/gillespie/data/simulations/u_track/wound_healing/constant_k"
output_dir="/work/users/s/m/smyersn/elston/projects/gillespie/data/train_val_datasets/u_track/wound_healing/constant_k"

for f in "$parent_dir"/*; do
    [ -f "$f" ] && files+=("$f")
done

# Create directories for every combination of parameters
for file in "${files[@]}"; do
    sbatch -J train_val_dataset -N 1 -n 1 --mem=32g -t 1:00:00 --output="./out/slurm-%j.out" --wrap="python generate_train_val_datasets.py $file $output_dir"
    # sbatch -p volta-gpu -N 1 -n 1 --mem=48g --qos gpu_access --gres=gpu:1 -t 1:00:00 --output="./out/slurm-%j.out" --wrap="python generate_train_val_datasets.py $file $output_dir"
done