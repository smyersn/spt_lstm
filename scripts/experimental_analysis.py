import sys, os

import scipy.io
from scipy.stats import expon
import numpy as np
import matplotlib.pyplot as plt
import os
import math
import random
import pickle
from pathlib import Path
import read_roi
from shapely.geometry import Point, LineString
from itertools import chain

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data import Subset

from run_gillespie import sample_from_dists, gillespie_simulation
from models import lstm, lstm_grl
from data_augmentation import normalize_dataset, standardize_dataset
from generate_train_val_datasets import TimeSeriesDataset
from analysis import plot_lstm_io, plot_training_curves, calculate_metrics, calculate_roc
from utils import set_seed, EarlyStopping, collate_fn   

torch.set_printoptions(threshold=sys.maxsize)
np.set_printoptions(threshold=sys.maxsize)

def roi_to_points(roi, spacing):
    """
    Generate a list of points evenly spaced along the polygon perimeter.
    
    Parameters:
        x_coords (list or array): x coordinates of the ROI vertices.
        y_coords (list or array): y coordinates of the ROI vertices.
        spacing (float): The desired distance between points along the perimeter.
    
    Returns:
        A list of (x, y) tuples representing points along the perimeter at an even spacing.
    """
    # Create a list of vertices and ensure the polygon is closed
    vertices = list(zip(roi['x'], roi['y']))
    if vertices[0] != vertices[-1]:
        vertices.append(vertices[0])
    
    # Compute the lengths of each segment and the cumulative length along the perimeter.
    segment_lengths = []
    for i in range(len(vertices) - 1):
        dx = vertices[i+1][0] - vertices[i][0]
        dy = vertices[i+1][1] - vertices[i][1]
        seg_length = math.hypot(dx, dy)
        segment_lengths.append(seg_length)
    cumulative_lengths = np.cumsum(segment_lengths)
    
    total_length = cumulative_lengths[-1]
    
    # Determine the number of evenly spaced points
    num_points = int(math.floor(total_length / spacing)) + 1
    
    x_coords = []
    y_coords = []
    
    # For each target distance along the perimeter, determine its coordinates
    for i in range(num_points):
        target_distance = i * spacing
        # Ensure we don't go past the total perimeter length due to rounding
        if target_distance > total_length:
            target_distance = total_length
        
        # Find which segment this target distance falls on.
        seg_index = np.searchsorted(cumulative_lengths, target_distance)
        
        # Determine the distance into this segment
        if seg_index == 0:
            d_into_seg = target_distance
        else:
            d_into_seg = target_distance - cumulative_lengths[seg_index - 1]
        
        seg_length = segment_lengths[seg_index]
        # Avoid division by zero for degenerate segments.
        t = d_into_seg / seg_length if seg_length != 0 else 0
        
        # Interpolate between the vertices to get the point
        x0, y0 = vertices[seg_index]
        x1, y1 = vertices[seg_index + 1]
        x = x0 + t * (x1 - x0)
        y = y0 + t * (y1 - y0)
        x_coords.append(x)
        y_coords.append(y)
    
    # Ensures all ROIS drawn CCW
    x = np.array(x_coords)
    y = np.array(y_coords)
    signed_area = 0.5 * np.sum(y[:-1]*np.roll(x, -1)[:-1] - x[:-1]*np.roll(y, -1)[:-1])
    
    if signed_area < 0:
        x_coords = x_coords[::-1]
        y_coords = y_coords[::-1]

    return x_coords, y_coords 
        
def create_cell_dict(parent_dir, min_frames=10):
    conditions = [
        d for d in os.listdir(parent_dir)
        if d != 'preds' and d != 'WT_5_60percentage561laserpower'
        and os.path.isdir(os.path.join(parent_dir, d))
    ]

    # Create dictionary dynamically
    cell_dict = {}

    # Gather short and long signals for all cells for each condition
    for condition in conditions:
        condition_long_short = []
        condition_x_coords = []
        condition_y_coords = []
                
        files = os.listdir(f'{parent_dir}/{condition}')
        cells = [cell for cell in files if "track" in cell]
    
        for cell in cells:
            cell_long_short = []
            cell_x_coords = []
            cell_y_coords = []
                    
            cell_data_array = np.loadtxt(f'{parent_dir}/{condition}/{cell}', 
                                        delimiter=',', skiprows=1, dtype=float)       

            # Break into list of arrays according to TrackID
            track_ids = np.unique(cell_data_array[:, 4])
            cell_data = [cell_data_array[cell_data_array[:, 4] == tid] for tid in track_ids]
            
            for track in cell_data:
                _len = len(track)

                if _len >= min_frames:
                    cell_long_short.append(np.column_stack((track[:, 6], track[:, 8])))
                    cell_x_coords.append(track[:, 0])
                    cell_y_coords.append(track[:, 1])

            condition_long_short.append(cell_long_short)
            condition_x_coords.append(cell_x_coords)
            condition_y_coords.append(cell_y_coords)

        # Add data to dictionary      
        cell_dict[condition] = {
            'tracks': condition_long_short,
            'x_coords': condition_x_coords,
            'y_coords': condition_y_coords}  
              
    return cell_dict

def experimental_inference(model, model_dir, train_dataset, threshold, parent_dir):
    # Prepare model (weights already loaded)
    device = 'cuda'
    model.to(device)

    # Define method of data augmentation
    augment = standardize_dataset
        
    # Load experimental data into cell_dict
    cell_dict = create_cell_dict(parent_dir)    
    
    n = len(cell_dict.keys())
    fig, axes = plt.subplots(n, 2, figsize=(5 * 2, 3 * n))  # 1 row, n columns of subplots

    for i, condition in enumerate(cell_dict):
        # Create lists to store condition info
        transitions_list = []
        lengths_list = []
        active_class_list = []
        
        active_x_coords = []
        active_y_coords = []
        inactive_x_coords = []
        inactive_y_coords = []
        probs_list = []
        preds_list = []

        for j, cell_tracks in enumerate(cell_dict[condition]['tracks']):
            # Create loaders for tracks
            x = [torch.from_numpy(track.astype(np.float32)) for track in cell_tracks]
            dataset = TimeSeriesDataset(x)
            subset = Subset(dataset, range(len(dataset)))
            augmented = augment(subset, train_dataset)
            loader = DataLoader(augmented, batch_size=len(augmented), shuffle=False, 
                                collate_fn=collate_fn)
            
            # Run inference on tracks
            model.eval()

            with torch.no_grad():
                for batch in loader:
                    sequences, lengths = batch
                    sequences = sequences.to(device)
                    pred_padded = model(sequences.float().to(device), lengths)
                    
                    pad_mask = torch.arange(
                    lengths.max()).expand(len(lengths), lengths.max()).to(device) < lengths.unsqueeze(1).to(device)
                    
                    probs_lstm = (pred_padded[pad_mask]).float().detach().cpu().numpy()
                    preds_lstm = (pred_padded[pad_mask] >= threshold).float().detach().cpu().numpy()
                    
                    # Split preds to get output sequences
                    split_indices = np.cumsum(lengths)[:-1]  # Cumulative sum, omit last value
                    probs_seqs_lstm = np.split(probs_lstm, split_indices)
                    preds_seqs_lstm = np.split(preds_lstm, split_indices)
                    
                    # Append to list
                    probs_list.append(probs_seqs_lstm)
                    preds_list.append([t.astype(np.int32) for t in preds_seqs_lstm])
                    
                    for seq in preds_seqs_lstm:
                        index_differences = np.diff((seq.flatten()))
                        transition_count = np.count_nonzero(index_differences)
                        transitions_list.append(transition_count)
                        lengths_list.append(len(seq))
                        active_class_list.append(np.count_nonzero((seq == 1)))
                        
            # Separate the coordinates based on the labels
            x = np.concatenate(cell_dict[condition]['x_coords'][j])
            y = np.concatenate(cell_dict[condition]['y_coords'][j])
            
            x_ones = x[preds_lstm.flatten().astype(np.int32) == 1]
            y_ones = y[preds_lstm.flatten().astype(np.int32) == 1]
            x_zeros = x[preds_lstm.flatten().astype(np.int32) == 0]
            y_zeros = y[preds_lstm.flatten().astype(np.int32) == 0]
            
            active_x_coords.append(x_ones)
            active_y_coords.append(y_ones)
            inactive_x_coords.append(x_zeros)
            inactive_y_coords.append(y_zeros)
                            
        active_percent = np.sum(active_class_list) / np.sum(lengths_list)  * 100
        av_transitions_lstm = sum(transitions_list) / len(transitions_list)
        transition_prob = np.sum(transitions_list) / sum(lengths_list)

        print(f'{condition}: {np.mean(lengths_list):.1f} frames, ' 
            f'{np.sum(active_class_list)/np.sum(lengths_list)*100:.1f}% active, ' 
            f'{av_transitions_lstm:.2f} transitions/sim, ' 
            f'{transition_prob*100:.2f}% transition prob.')
        
        # 2D histogram (heatmap) with 50x50 bins
        heatmap = axes[i, 0].hist(lengths_list, bins=50, range=(0, 150), edgecolor='black')
        heatmap = axes[i, 1].hist(transitions_list, bins=6, range=(0, 6), edgecolor='black', align='left')

        # Set title and labels
        axes[i, 0].set_xlabel('Track Length')
        axes[i, 0].set_ylabel(f'Frequency ({condition})')
        axes[i, 0].set_xlim((0, 150))
            
        axes[i, 1].set_xlabel('Transitions/Simulation')
        axes[i, 1].set_ylabel(f'Frequency ({condition})')
        axes[i, 1].set_xlim((-0.5, 6.5))
        
        cell_dict[condition].update({
            'active_x_coords': active_x_coords,
            'active_y_coords': active_y_coords,
            'inactive_x_coords': inactive_x_coords,
            'inactive_y_coords': inactive_y_coords,
            'probs': probs_list,
            'preds': preds_list})
        
    outdir = os.path.join(model_dir, "analysis_figs")
    os.makedirs(outdir, exist_ok=True)    # creates the dir if it doesn’t exist

    plt.tight_layout()
    plt.savefig(f'{model_dir}/analysis_figs/track_histograms.png')  
          
    return cell_dict

def plot_cells(cell_dict_coords, model_dir):
    for condition in cell_dict_coords:   
        # Get number of cells, calculate rows and columns for figure
        n = len(cell_dict_coords[condition]['tracks'])
        columns = 4
        rows = math.ceil(len(cell_dict_coords[condition]['tracks']) / columns)
        
        # Create figure for condition
        r, c = 0, 0
        fig, axes = plt.subplots(rows, columns, figsize=(4*columns, 4*rows))  # 1 row, n columns of subplots
        
        for i, cell in enumerate(cell_dict_coords[condition]['tracks']):
            # Plot the points
            ax = axes[r, c]
            ax.scatter(cell_dict_coords[condition]['inactive_x_coords'][i],
                       cell_dict_coords[condition]['inactive_y_coords'][i],
                       color='blue', s=0.15, label='Inactive')  # Plot 0s in blue
            
            ax.scatter(cell_dict_coords[condition]['active_x_coords'][i],
                       cell_dict_coords[condition]['active_y_coords'][i],
                       color='red', s=0.15, label='Active')  # Plot 1s in red

            # Add labels and legend
            if r == 0 and c == 0:
                ax.legend(fontsize=10)
            ax.set_title(f'{condition} Cell {i}', fontsize=16)
            
            c += 1
            
            if c % columns == 0:
                r += 1
                c = 0
            
        plt.tight_layout()
        plt.savefig(f'{model_dir}/{condition}_cells.png')  