import torch
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random

def set_seed(seed):
    # Set the seed for Python random module
    random.seed(seed)
    
    # Set the seed for NumPy
    np.random.seed(seed)
    
    # Set the seed for PyTorch
    torch.manual_seed(seed)
    
    # For multi-GPU training, ensure that each GPU gets a different seed
    torch.cuda.manual_seed_all(seed)
    
    # Ensure deterministic behavior for CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class EarlyStopping:
    def __init__(self, patience=100, delta=0, path='lstm_weights.pth'):
        """
        Args:
            patience (int): Number of epochs with no improvement after which training will be stopped.
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
            path (str): Path to save the best model checkpoint.
        """
        self.patience = patience
        self.delta = delta
        self.path = path
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        # Initialize best_loss with the first validation loss
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        # Check if validation loss has improved
        elif val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, model):
        """Saves model when validation loss decreases."""
        torch.save(model.state_dict(), self.path)
        
# Create DataLoaders
def collate_fn(batch):
    # batch: list of tuples (input_sequence, label_sequence, sequence_length)
    # for training or (input_secquence, sequence_length) for inference
    
    if len(batch[0]) == 2: # (inference)
        sequences, lengths = zip(*batch)
        
        # Pad the sequences and labels to the maximum length in the batch
        padded_sequences = pad_sequence(sequences, batch_first=True)   
        lengths = torch.tensor(lengths)  # Convert lengths to tensor
        
        return padded_sequences, lengths

    elif len(batch[0]) == 3: # training
        sequences, labels, lengths = zip(*batch)

        # Pad the sequences and labels to the maximum length in the batch
        padded_sequences = pad_sequence(sequences, batch_first=True)   
        lengths = torch.tensor(lengths)  # Convert lengths to tensor
        
        padded_labels = pad_sequence(labels, batch_first=True)

        return padded_sequences, padded_labels, lengths