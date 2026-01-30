#!/bin/bash

source ~/.bashrc
conda activate binns

parent_dir="/work/users/s/m/smyersn/elston/projects/gillespie/data/train_val_datasets/u_track/wound_healing/constant_k"
output_dir="/work/users/s/m/smyersn/elston/projects/gillespie/models/lstm/u_track/wound_healing/constant_k"

mkdir -p $output_dir

# LSTM
datasets=()
for f in "$parent_dir"/*; do
  # only regular files AND names that do *not* contain "SUBSET"
  if [[ -f "$f" && "$f" != *SUBSET* ]]; then
    datasets+=("$f")
  fi
done

num_layers=("2")
hidden_sizes=("16")
dropout_ps=("0.5")
learning_rates=("0.001")

# Create directories for every combination of parameters
for dataset in "${datasets[@]}"; do
    for num_layer in "${num_layers[@]}"; do
        for hidden_size in "${hidden_sizes[@]}"; do
            for dropout_p in "${dropout_ps[@]}"; do
                for learning_rate in "${learning_rates[@]}"; do
                    # Name model
                    # model_name="lstm_num_layer_${num_layer}_hidden_size_${hidden_size}"
                    laser=$(basename "$(dirname "$dataset")")
                    base_file=$(basename "$dataset" .pkl)
                    suffix=$(echo "$base_file" | sed -E 's/^datasets_10mil_//')
                    model_name="${laser}_$suffix"

                    # Create directory
                    model_dir="${output_dir}/${model_name}"

                    mkdir -p $model_dir

                    # Create configuration files
                    config_file="$model_dir/config.cfg"
                    echo "datasets=\"$dataset\"" >> "$config_file"
                    echo "num_layers=\"$num_layer\"" >> "$config_file"
                    echo "hidden_size=\"$hidden_size\"" >> "$config_file"
                    echo "dropout_p=\"$dropout_p\"" >> "$config_file"
                    echo "learning_rate=\"$learning_rate\"" >> "$config_file"

                    sbatch -p volta-gpu -N 1 -n 1 --mem=48g --qos=gpu_access --gres=gpu:1 -t 24:00:00 --output="$model_dir/slurm-%j.out" --wrap="python /work/users/s/m/smyersn/elston/projects/gillespie/scripts/train_model.py $model_dir"
                    # python /work/users/s/m/smyersn/elston/projects/gillespie/scripts/train_model.py $model_dir
                done
            done
        done
    done
done