import scipy.io
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import pickle
import torch
import itertools
import multiprocessing
from tqdm import tqdm

def sample_from_dist(counts, xedges, yedges, num_samples=1):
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

    return x_samples, y_samples

def gillespie_to_dist(dists, A_history_interp):
    
    parent_dir = '/work/users/s/m/smyersn/elston/projects/gillespie/data/cell_tracks/'
    conditions = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]

    # Create dictionary for conditions
    conditions_dict = {}

    # Gather short and long signals for all cells for each condition
    for condition in conditions:
        long_signals = []
        short_signals = []
        
        cells = os.listdir(f'{parent_dir}/{condition}')
        
        for cell in cells:
            data = scipy.io.loadmat(f'{parent_dir}/{condition}/{cell}')
            
            for i in range(len(data['tracks'])):
                long_signals.append(data['tracks'][i][0][:, 4])
                short_signals.append(data['tracks'][i][0][:, 7])
            
        long_signals = np.concatenate(long_signals)
        short_signals = np.concatenate(short_signals)
        
        # Create np histogram for each condition       
        counts, xedges, yedges = np.histogram2d(long_signals, short_signals, bins=100)

        # Add data to dictionary      
        conditions_dict[condition] = {
            'long': long_signals,
            'short': short_signals,
            'counts': counts,
            'xedges': xedges,
            'yedges': yedges}

        # Add noise by sampling distributions
        A_history_long = np.zeros_like(A_history_interp)
        A_history_short = np.zeros_like(A_history_interp)

    for i, state in enumerate(A_history_interp):
        state = int(state)
        A_history_long[i], A_history_short[i] = sample_from_dist(
            conditions_dict[dists[state]]['counts'], 
            conditions_dict[dists[state]]['xedges'],
            conditions_dict[dists[state]]['yedges'])
        
    return A_history_long, A_history_short

def interpolate_gillespie_simulation(time_points, A_history):
    # Define parameters for interpolation
    transition_times = time_points[1:]
    t_max = np.max(transition_times)
    dt = 0.001

    t_interp = np.arange(0, t_max + dt, dt)
    A_history_interp = np.zeros_like(t_interp)

    # Fix last time point
    t_interp[-1] = time_points[-1]

    i = 0

    for j, t, in enumerate(t_interp):
        
        if t > transition_times[i]:
            i += 1
        
        A_history_interp[j] = A_history[i]
        
    return t_interp, A_history_interp

def gillespie_simulation(params, tmax=10):
    # Unpack parameters
    A0, I0, ki, ka, koa, koi = params
    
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
        dt = np.random.exponential(1 / total_rate)
        t += dt
        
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
        time_points, A_history)
    
    long_intensity, short_intensity = gillespie_to_dist(
        ['mCBD-T17N', 'G12V'], A_history_interp)
    
    return t_interp, A_history_interp, long_intensity, short_intensity, time_points

if __name__ == '__main__':        
    # Define parameters
    t_max = 10
    repeats = 1000000

    # kis = kas = kois = koas = range(1, 21)
    # kis = [19.99]  
    # kas = [8.74]
    # kois = [16.73]
    # koas = [15.39]

    # kinetic_params_tuples = list(itertools.product(kis, kas, koas, kois))
    # kinetic_params = [list(item) for item in kinetic_params_tuples]
    kinetic_params = [[random.uniform(0, 50) for _ in range(4)] for _ in range(repeats)]

    A0s = random.choices([0, 1], k=len(kinetic_params))
    I0s = [1-A0 for A0 in A0s]

    gillespie_params = [[A0] + [I0] + kinetic_param for A0, I0, kinetic_param in zip(A0s, I0s, kinetic_params)]

    # Number of CPUs to use
    num_cpus = 32

    # Create a pool of worker processes
    with multiprocessing.Pool(processes=num_cpus) as pool:
        # Parallelize the simulation for each parameter combination and repeat
        # time_points, A_history, I_history = pool.map(gillespie_simulation, gillespie_params)
        # output = pool.map(gillespie_simulation, gillespie_params)
        results = list(tqdm(pool.imap(gillespie_simulation, gillespie_params),
                            total=len(gillespie_params)))
                            
    # Pickle simulations
    with open('../data/gillespie_simulations_mixed_params.pkl', 'wb') as f:
        pickle.dump(results, f)