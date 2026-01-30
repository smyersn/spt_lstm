import numpy as np
import os, sys
import pickle

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

class TimeSeriesDataset(Dataset):
    def __init__(self, data, labels=None):
        # data: list of variable-length tensors (each tensor is a sequence of time points with two features)
        # labels: list of corresponding label tensors (each tensor is a sequence of 0 or 1 states)
        self.data = data
        self.labels = labels if labels else None
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Return a tuple of (input_sequence, label_sequence, sequence_length)
        sequence = self.data[idx]
        length = sequence.size(0)  # Get the number of time steps (sequence length)
        
        if self.labels:
            label = self.labels[idx]
            return sequence, label, length

        else:
            return sequence, length

if __name__ == '__main__':
    # Load vars
    sim_file = str(sys.argv[1])
    output_dir = str(sys.argv[2])
    
    sim_filename = os.path.basename(sim_file)

    dataset_filename = sim_filename.replace("gillespie", "datasets")
    dataset_file = f'{output_dir}/{dataset_filename}'
    
    if not os.path.exists(dataset_file):
        with open(sim_file, 'rb') as file:
            sims = pickle.load(file)

        # Format training data   
        x_sim = [torch.from_numpy(np.column_stack((sim[1], sim[2]))).float() for sim in sims if len(sim[1]) >= 5]
        y_sim = [torch.from_numpy(sim[0]).float() for sim in sims if len(sim[1]) >= 5]

        dataset = TimeSeriesDataset(x_sim, y_sim)

        # Define the sizes for training and validation sets
        train_size = int(0.8 * len(dataset))
        val_size = int(0.1 * len(dataset))
        test_size = len(dataset) - train_size - val_size

        # Split the dataset into training and validation sets
        train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
        
        # Pickle simulations
        with open(dataset_file, 'wb') as f:
            pickle.dump((train_dataset, val_dataset, test_dataset), f)
