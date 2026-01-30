import torch
import copy
from torch.utils.data import Subset
from generate_train_val_datasets import TimeSeriesDataset

def normalize_dataset(dataset_to_normalize, dataset_to_normalize_to):
    # Calculate mean and standard deviation for long and short channels
    all_sequences = torch.cat([data[0] for data in dataset_to_normalize_to], dim=0) 
    mean = torch.mean(all_sequences, dim=0)
    std = torch.std(all_sequences, dim=0)
    
    # Normalize each sequence in the dataset
    normalized_sequences = []
    labels = []
    
    for sim in dataset_to_normalize: 
        sequence = sim[0]
        normalized_sequence = (sequence - mean) / std
        normalized_sequences.append(normalized_sequence)

        if dataset_to_normalize.dataset.labels:
            labels.append(sim[1])

    if dataset_to_normalize.dataset.labels:
        normalized_dataset = TimeSeriesDataset(normalized_sequences, labels)
        
    else:
         normalized_dataset = TimeSeriesDataset(normalized_sequences)
         
    normalized_subset = Subset(normalized_dataset, range(len(normalized_dataset)))

    return normalized_subset

def standardize_dataset(dataset_to_standardize, dataset_to_standardize_to):
    # Calculate mean and standard deviation for long and short channels
    all_sequences = torch.cat([data[0] for data in dataset_to_standardize_to], dim=0) 
    min = torch.min(all_sequences, dim=0)[0]
    max = torch.max(all_sequences, dim=0)[0]
    
    # Normalize each sequence in the dataset
    normalized_sequences = []
    labels = []
    
    # sim is (sequence, label, length) for training or (sequence, length) for
    # inference
    for sim in dataset_to_standardize: 
        sequence = sim[0]
        normalized_sequence = (sequence - min) / (max - min)
        normalized_sequences.append(normalized_sequence)
        
        if dataset_to_standardize.dataset.labels:
            labels.append(sim[1])
    
    if dataset_to_standardize.dataset.labels:
        standardized_dataset = TimeSeriesDataset(normalized_sequences, labels)
    
    else:
        standardized_dataset = TimeSeriesDataset(normalized_sequences)
        
    standardized_subset = Subset(standardized_dataset, range(len(standardized_dataset)))

    return standardized_subset