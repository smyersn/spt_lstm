#!/bin/bash

source ~/.bashrc
conda activate binns

# parent_dir="../models/lstm/ki_ka_fixed/ki_9.99_ka_4.37"
parent_dir="../models/lstm/ki_ka_intervals/ki_0_5_ka_0_2.5"

mkdir -p $parent_dir

# LSTM
# datasets="/work/users/s/m/smyersn/elston/projects/gillespie/data/train_val_datasets/ki_ka_fixed/datasets_10mil_ki_9.99_ka_4.37_gt_5.pkl"
datasets="/work/users/s/m/smyersn/elston/projects/gillespie/data/train_val_datasets/ki_ka_intervals/datasets_10mil_ki_0_5_ka_0_2.5.pkl"
num_layers=("2")
hidden_sizes=("16")
dropout_ps=("0.5")
learning_rates=("0.001")

# Create directories for every combination of parameters
for num_layer in "${num_layers[@]}"; do
    for hidden_size in "${hidden_sizes[@]}"; do
        for dropout_p in "${dropout_ps[@]}"; do
            for learning_rate in "${learning_rates[@]}"; do
                # Name model
                model_name="lstm_num_layer_${num_layer}_hidden_size_${hidden_size}"

                # Create directory
                model_dir="${parent_dir}/${model_name}"

                mkdir -p $model_dir

                # Create configuration files
                config_file="$model_dir/config.cfg"
                echo "datasets=\"$datasets\"" >> "$config_file"
                echo "num_layers=\"$num_layer\"" >> "$config_file"
                echo "hidden_size=\"$hidden_size\"" >> "$config_file"
                echo "dropout_p=\"$dropout_p\"" >> "$config_file"
                echo "learning_rate=\"$learning_rate\"" >> "$config_file"

                sbatch -p volta-gpu -N 1 -n 1 --mem=64g --qos=gpu_access --gres=gpu:1 -t 48:00:00 --output="./$model_dir/slurm-%j.out" --wrap="python /work/users/s/m/smyersn/elston/projects/gillespie/scripts/train_model_experimental.py $model_dir"
                # python /work/users/s/m/smyersn/elston/projects/gillespie/scripts/train_model_experimental.py $model_dir
            done
        done
    done
done