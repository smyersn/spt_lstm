import scipy.io
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import itertools
import pickle

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader, random_split

class TimeSeriesDataset(Dataset):
    def __init__(self, data, labels):
        # data: list of variable-length tensors (each tensor is a sequence of time points with two features)
        # labels: list of corresponding label tensors (each tensor is a sequence of 0 or 1 states)
        self.data = data
        self.labels = labels
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Return a tuple of (input_sequence, label_sequence, sequence_length)
        sequence = self.data[idx]
        label = self.labels[idx]
        length = sequence.size(0)  # Get the number of time steps (sequence length)
        return sequence, label, length

if __name__ == '__main__':
    # Load training data from pickle file
    data = '/work/users/s/m/smyersn/elston/projects/gillespie/data/gillespie_simulations_big.pkl'

    with open(data, 'rb') as file:
        sims = pickle.load(file)

    # Format training data
    x_sim = [torch.from_numpy(np.column_stack((sim[2], sim[3]))).float() for sim in sims]
    y_sim = [torch.from_numpy(sim[1]).float() for sim in sims]

    dataset = TimeSeriesDataset(x_sim, y_sim)

    # Define the sizes for training and validation sets
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    # Split the dataset into training and validation sets
    # train_dataset[0] = first example (intensities, state, len)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Pickle simulations
    with open('../data/train_val_datasets_big.pkl', 'wb') as f:
        pickle.dump((train_dataset, val_dataset), f)
