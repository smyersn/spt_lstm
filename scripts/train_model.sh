#!/bin/bash

source ~/.bashrc
conda activate binns

parent_dir="../models/lstm/repeat_18_bidirectional"
# parent_dir="../models/test"

mkdir -p $parent_dir

# LSTM
num_layers=("2" "4" "6")
hidden_sizes=("4" "8" "16" "32" "64" "128")
dropout_ps=("0.5")
learning_rates=("0.001")

# CNN
# num_layers=("1")
# hidden_sizes=("4" "8" "16" "32")
# dropout_ps=("0.5")
# learning_rates=("0.0001" "0.001")

# Test
# num_layers=("1")
# hidden_sizes=("4")
# dropout_ps=("0.5")
# learning_rates=("0.001")

# Create directories for every combination of parameters
for num_layer in "${num_layers[@]}"; do
    for hidden_size in "${hidden_sizes[@]}"; do
        for dropout_p in "${dropout_ps[@]}"; do
            for learning_rate in "${learning_rates[@]}"; do
                # Name model
                model_name="lstm_num_layer_${num_layer}_hidden_size_${hidden_size}_learning_rate_${learning_rate}"

                # Create directory
                model_dir="${parent_dir}/${model_name}"

                mkdir -p $model_dir

                # Create configuration files
                config_file="$model_dir/config.cfg"
                echo "num_layers=\"$num_layer\"" >> "$config_file"
                echo "hidden_size=\"$hidden_size\"" >> "$config_file"
                echo "dropout_p=\"$dropout_p\"" >> "$config_file"
                echo "learning_rate=\"$learning_rate\"" >> "$config_file"

                sbatch -p volta-gpu -N 1 -n 1 --mem=64g --qos=gpu_access --gres=gpu:1 -t 48:00:00 --output="./$model_dir/slurm-%j.out" --wrap="python /work/users/s/m/smyersn/elston/projects/gillespie/scripts/train_model.py $model_dir"
            done
        done
    done
done