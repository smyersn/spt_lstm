import scipy.io
import numpy as np
import matplotlib.pyplot as plt
import os, sys
import random
import pickle
import torch
import multiprocessing
from tqdm import tqdm
import time

def generate_utrack_dists(parent_dir, mb=None):
    all_conditions = os.listdir(parent_dir)
    
    if 'G12V' in all_conditions:
        pos_control = 'G12V' 
    elif 'Q61L' in all_conditions:
        pos_control = 'Q61L'
    elif 'CBD-G12V' in all_conditions:
        pos_control = 'CBD-G12V'

    conditions = ['mCBD-T17N', pos_control]
        
    # Create dictionary for conditions
    distributions = {}

    # Gather short and long signals for all cells for each condition
    for condition in conditions:
        condition_long_short = []
        
        files = os.listdir(f'{parent_dir}/{condition}')
        cells = [cell for cell in files if "csv" in cell]
    
        for cell in cells:
            cell_data_array = np.loadtxt(f'{parent_dir}/{condition}/{cell}', 
                                        delimiter=',', skiprows=1, dtype=float)       

            # Break into list of arrays according to TrackID
            track_ids = np.unique(cell_data_array[:, 4])
            cell_data = [cell_data_array[cell_data_array[:, 4] == tid] for tid in track_ids]
            
            for track in cell_data:
                _len = len(track)

                if _len >= 20:
                    x = track[:, 6]
                    y = track[:, 8]
                    
                    if mb:
                        if filter_dist_by_line(x, y, mb[0], mb[1], condition):
                            condition_long_short.append(np.column_stack((x, y)))
                    else:
                        condition_long_short.append(np.column_stack((x, y)))
        
        # Create np histogram for each condition       
        counts, xedges, yedges = np.histogram2d(np.concatenate(condition_long_short)[:, 0].flatten(),
                                                np.concatenate(condition_long_short)[:, 1].flatten(),
                                                range=[[22000, 30000], [22000, 30000]], bins=250)

        # Add data to dictionary      
        distributions[condition] = {
            'counts': counts,
            'xedges': xedges,
            'yedges': yedges}
        
    return distributions

def generate_dists(parent_dir, m, b, selected=False):
    all_conditions = os.listdir(parent_dir)
    
    if 'G12V' in all_conditions:
        pos_control = 'G12V' 
    elif 'Q61L' in all_conditions:
        pos_control = 'Q61L'
    elif 'CBD-G12V' in all_conditions:
        pos_control = 'CBD-G12V'

    conditions = ['mCBD-T17N', pos_control]
    
    if selected == False:
        info = 'TrackInfo'
    else:
        info == 'SelectedTrackInfo'    
    
    # Create dictionary for conditions
    distributions = {}

    # Gather short and long signals for all cells for each condition
    for condition in conditions:
        condition_long_short = []
        condition_x_coords = []
        condition_y_coords = []
        
        files = os.listdir(f'{parent_dir}/{condition}')
        cells = [cell for cell in files if "track" in cell]
        
        for cell in cells:
            data = scipy.io.loadmat(f'{parent_dir}/{condition}/{cell}')
            
            for i in range(len(data[info])):
                _len = len(data[info][i][0][7])
                if _len >= 20:
                    x = data[info][i][0][7]
                    y = data[info][i][0][8]
                    
                    if filter_dist_by_line(x, y, m, b, condition):
                        condition_long_short.append(np.column_stack((x, y)))
                        condition_x_coords.append(data[info][i][0][11][:, 0])
                        condition_y_coords.append(data[info][i][0][12][:, 0])
                        
        # Create np histogram for each condition       
        counts, xedges, yedges = np.histogram2d(np.concatenate(condition_long_short)[:, 0].flatten(),
                                                np.concatenate(condition_long_short)[:, 1].flatten(),
                                                range=[[0, 7500], [0, 7500]], bins=250)

        # Add data to dictionary      
        distributions[condition] = {
            'counts': counts,
            'xedges': xedges,
            'yedges': yedges}
        
    return distributions

def filter_dist_by_line(x, y, m, b, condition):
    x_av, y_av = np.mean(x), np.mean(y)
    y_line = m * x_av + b

    if y_av >= y_line:
        if condition in ['G12V', 'Q61L', 'CBD-G12V']:
            return True
        elif condition == 'mCBD-T17N':
            return False
    elif y_av < y_line:
        if condition in ['G12V', 'Q61L', 'CBD-G12V']:
            return False
        elif condition == 'mCBD-T17N':
            return True
        
def sample_from_dists(counts, xedges, yedges, num_samples=1):
    # Normalize heatmap to create a probability distribution
    counts_prob = counts / counts.sum()

    # Flatten the heatmap and compute cumulative probability for sampling
    counts_flat = counts_prob.flatten()
    cumulative_prob = np.cumsum(counts_flat)

    # Sample bin indices based on the cumulative probability
    random_values = np.random.rand(num_samples)
    bin_indices = np.searchsorted(cumulative_prob, random_values)

    # Convert flat bin indices to 2D bin coordinates
    bin_x_indices, bin_y_indices = np.unravel_index(bin_indices, counts.shape)

    # Now sample random points within each bin
    x_samples = np.random.uniform(xedges[bin_x_indices], xedges[bin_x_indices + 1])
    y_samples = np.random.uniform(yedges[bin_y_indices], yedges[bin_y_indices + 1])

    if num_samples == 1:
        return x_samples.item(), y_samples.item()
    
    else:
        return x_samples, y_samples

def gillespie_data_to_sampled_data(dists, A_history_interp):

    # Create arrays to stor sampled data
    A_history_long = np.zeros_like(A_history_interp)
    A_history_short = np.zeros_like(A_history_interp)

    for i, state in enumerate(A_history_interp):
        condition = list(dists.keys())[int(state)]

        A_history_long[i], A_history_short[i] = sample_from_dists(
            dists[condition]['counts'], 
            dists[condition]['xedges'],
            dists[condition]['yedges'])
        
    return A_history_long, A_history_short

def interpolate_gillespie_simulation(time_points, A_history, dt):
    transition_times = time_points[1:]
    # Fix: Ensure the grid covers the final event
    final_time = np.max(transition_times)
    
    # We add dt to the stop value to ensure the final time is covered
    t_interp = np.arange(0, final_time + dt, dt)
    
    A_history_interp = np.zeros_like(t_interp)
    i = 0

    for j, t in enumerate(t_interp):
        # Determine the state at time t
        # We need to find the interval time_points[i] <= t < time_points[i+1]
        
        # Advance i if t has passed the next transition
        while i < len(transition_times) and t >= transition_times[i]:
            i += 1
            
        # Safety check for end of list
        if i >= len(A_history):
            i = len(A_history) - 1
            
        A_history_interp[j] = A_history[i]
        
    return t_interp, A_history_interp

def generate_kinetic_params(repeats, k_max):
    # if method == 'fixed':
    #     # Create lists of combinations of kinetic parameters
    #     params = [19.99, 8.74, 16.73, 15.39] #ki, ka, koi, koa 
    #     kinetic_params = [params[:] for _ in range(repeats)]
    
    # elif method == 'mixed':
    #     kinetic_params = [np.random.uniform(0, 50, 4) for _ in range(repeats)].tolist()
        
    # elif method == "intervals":
    #     # kis = np.random.rand(repeats) * 5 + (4.99 - 2.5)
    #     # kas = np.random.rand(repeats) * 4.37 + (2.19 - 2.19)
    #     # # kas = np.random.rand(repeats) * 5 + (4.37 - 2.5)
    #     # kois = np.random.rand(repeats) * 5 + (16.73 - 2.5)
    #     # koas = np.random.rand(repeats) * 5 + (15.39 - 2.5)
        
    #     kis = np.random.rand(repeats) * 5
    #     kas = np.random.rand(repeats) * 5
    #     kois = np.random.rand(repeats) * 5 + (16.73 - 2.5)
    #     koas = np.random.rand(repeats) * 5 + (15.39 - 2.5)
        
    #     kinetic_params = [[kis[i], kas[i], kois[i], koas[i]] for i in range(repeats)]

    # else:
    #     raise ValueError('Invalid method specified for kinetic_params generation')
    
    # kis = np.random.rand(repeats) * k_max
    # kas = np.random.rand(repeats) * k_max
    kis = np.ones(repeats) * k_max
    kas = np.ones(repeats) * k_max
    kois = np.random.rand(repeats) * 5 + (16.73 - 2.5)
    koas = np.random.rand(repeats) * 5 + (15.39 - 2.5)
    
    kinetic_params = [[kis[i], kas[i], kois[i], koas[i]] for i in range(repeats)]

    return kinetic_params

def gillespie_simulation(params):
    # Set seed
    seed = random.randint(0, 2**32)
    np.random.seed(seed)
    random.seed(seed)

    # Unpack parameters
    dists, dt, tmax, A0, I0, ki, ka, koa, koi = params
    
    # Initial parameters
    t = 0
    A = A0
    I = I0
    
    # Initialize lists to store species and time values
    time_points = [t]
    A_history = [A]
    I_history = [I]

    # Gillespie loop
    while t < tmax and (A > 0 or I > 0):
        # Reaction propensities (rates)
        propensities = [
            ki * A,    # A -> I
            ka * I,    # I -> A
            koa * A,   # A leaves membrane
            koi * I    # I leaves membrane
        ]
        
        total_rate = sum(propensities)
        
        # Time to the next reaction
        t_r = np.random.exponential(1 / total_rate)
        t += t_r
        
        # Determine reaction
        rand = np.random.rand() * total_rate
        if rand < propensities[0]:
            # A -> I
            A -= 1
            I += 1
        elif rand < propensities[0] + propensities[1]:
            # I -> A
            I -= 1
            A += 1
        elif rand < propensities[0] + propensities[1] + propensities[2]:
            # A leaves membrane
            A -= 1
        else:
            # I leaves membrane
            I -= 1
        
        # Record time and
        time_points.append(t)
        A_history.append(A)
        I_history.append(I)

    t_interp, A_history_interp = interpolate_gillespie_simulation(
        time_points, A_history, dt)    

    # SLOW STEP (7 seconds)
    long_intensity, short_intensity = gillespie_data_to_sampled_data(
        dists, A_history_interp)

    # return t_interp, A_history_interp, long_intensity, short_intensity, time_points
    return A_history_interp, long_intensity, short_intensity

if __name__ == '__main__':
    # Gather parameters from bash script
    parent_dir = str(sys.argv[1])
    m, b = float(sys.argv[2]), float(sys.argv[3])
    k_max = float(sys.argv[4])
    output_dir = str(sys.argv[5])
    
    # Define simulation parameters
    # repeats = 10_000_000 # training/val set
    repeats = 500_000 # training/val set
    # num_cpus = 128
    num_cpus = 64
    dt = 0.02
    tmax = 25
        
    # dists = generate_dists(parent_dir, m, b, selected=False)
    dists = generate_utrack_dists(parent_dir, [m, b])

    # Generate set of kinetic parameters for simulations
    kinetic_params = generate_kinetic_params(repeats, k_max)

    # Create random initial conditions (is it active or inactive)
    A0s = random.choices([0, 1], k=len(kinetic_params))
    I0s = [1-A0 for A0 in A0s]
    
    # Combine kinetic params and IC's for simulation input
    gillespie_params = [[dists] + [dt] + [tmax] + [A0] + [I0] + kinetic_param for A0, I0, kinetic_param in zip(A0s, I0s, kinetic_params)]

    # Create a pool of worker processes
    with multiprocessing.Pool(processes=num_cpus) as pool:
        # Parallelize the simulation for each parameter combination and repeat
        results = list(tqdm(pool.imap(gillespie_simulation, gillespie_params),
                            total=len(gillespie_params)))
        
    # Pickle simulations
    # with open(f'{output_dir}/gillespie_10mil_kmax_{k_max}_SUBSET.pkl', 'wb') as f:
    # with open(f'{output_dir}/gillespie_10mil_kmax_{k_max}.pkl', 'wb') as f:
    with open(f'{output_dir}/gillespie_10mil_k_{k_max}_SUBSET.pkl', 'wb') as f:
        pickle.dump(results, f)