#!/bin/bash

source ~/.bashrc
conda activate binns

parent_dir="../models/repeat_9_smaller_batch_size_longer_time_limit"

mkdir -p $parent_dir

# Define training data
# num_layers=("2" "3")
# hidden_sizes=("32" "64" "128")
# dropout_ps=("0.2" "0.5")
num_layers=("1")
hidden_sizes=("32")
dropout_ps=("0.5")


# Create directories for every combination of parameters
for num_layer in "${num_layers[@]}"; do
    for hidden_size in "${hidden_sizes[@]}"; do
        for dropout_p in "${dropout_ps[@]}"; do
            # Name model
            model_name="lstm_num_layer_${num_layer}_hidden_size_${hidden_size}_dropout_p_${dropout_p}"

            # Create directory
            model_dir="${parent_dir}/${model_name}"

            mkdir -p $model_dir

            # Create configuration files
            config_file="$model_dir/config.cfg"
            echo "num_layers=\"$num_layer\"" >> "$config_file"
            echo "hidden_size=\"$hidden_size\"" >> "$config_file"
            echo "dropout_p=\"$dropout_p\"" >> "$config_file"

            python /work/users/s/m/smyersn/elston/projects/gillespie/scripts/train_lstm.py $dir_name
            
        done
    done
done