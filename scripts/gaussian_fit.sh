#!/bin/bash

source ~/.bashrc
conda activate binns
set -euo pipefail

# ==== USER CONFIGURATION ====
CSV_ROOT="/work/users/s/m/smyersn/elston/projects/gillespie/data/cell_tracks/u_track/wound_healing/"
IMG_ROOT="/work/users/s/m/smyersn/elston/projects/gillespie/data/tiffs/u_track/wound_healing/"
PYTHON_SCRIPT="/path/to/your_script.py"
# =============================

# Loop over each condition (subdirectory in CSV_ROOT)
for condition in "$CSV_ROOT"/*; do
    cond_name=$(basename "$condition")
    csv_dir="$CSV_ROOT/$cond_name"
    img_dir="$IMG_ROOT/$cond_name"

    # Make sure matching condition exists in both roots
    if [ ! -d "$img_dir" ]; then
        echo "Warning: no matching image directory for condition '$cond_name'"
        continue
    fi

    # Loop through CSV files in this condition
    for csv_file in "$csv_dir"/*.csv; do
        [ -e "$csv_file" ] || continue  # skip if no files
        cell_num=$(basename "$csv_file" | grep -oP '(?<=Cell)\d+' | awk '{printf "%02d", $1}')

        long_tif="$img_dir/long_wavelength_${cell_num}.tif"
        short_tif="$img_dir/short_wavelength_${cell_num}.tif"

        if [ -f "$long_tif" ] && [ -f "$short_tif" ]; then
            echo "Submitting job for $cond_name - Cell $cell_num"
            sbatch -p general -N 1 -n 1 --mem=16g -t 2:00:00 --wrap="python gaussian_fit.py $long_tif $short_tif $csv_file"
        else
            echo "Missing TIFFs for $cond_name - Cell $cell_num"
        fi
    done
done