import sys, os
file_dir = os.path.dirname(os.path.realpath(__file__))
repo_start = f'{file_dir}/../'
sys.path.append(repo_start)

from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import pickle
import torch
import copy
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data import random_split, Subset

from generate_train_val_datasets import TimeSeriesDataset
from models import lstm, cnn 

import torch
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

def normalize_datasets(dataset_to_normalize, dataset_to_normalize_to):
    # Calculate min and max vals for training data
    long_min = min([torch.min(x[0][:, 0]) for x in dataset_to_normalize_to])
    long_max = max([torch.max(x[0][:, 0]) for x in dataset_to_normalize_to])
    short_min = min([torch.min(x[0][:, 1]) for x in dataset_to_normalize_to])
    short_max = max([torch.max(x[0][:, 1]) for x in dataset_to_normalize_to])
    
    # Copy dataset to so it can be over-written with normalized data
    normalized_dataset = copy.deepcopy(dataset_to_normalize)

    # Normalize training data instensities between 0 and 1 and send to cuda
    for i in range(len(dataset_to_normalize)):    
        normalized_dataset[i][0][:, 0] = (dataset_to_normalize[i][0][:, 0] - long_min) / (long_max - long_min)
        normalized_dataset[i][0][:, 1] = (dataset_to_normalize[i][0][:, 1] - short_min) / (short_max - short_min)
            
    return normalized_dataset

# Create DataLoaders
def collate_fn(batch):
    # batch: list of tuples (input_sequence, label_sequence, sequence_length)
    sequences, labels, lengths = zip(*batch)
    
    # Pad the sequences and labels to the maximum length in the batch
    padded_sequences = pad_sequence(sequences, batch_first=True)
    padded_labels = pad_sequence(labels, batch_first=True)
    
    lengths = torch.tensor(lengths)  # Convert lengths to tensor
    
    return padded_sequences, padded_labels, lengths
    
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

if __name__ == '__main__':        

    # Load LSTM parameters from config file
    config = {}
    dir_name = sys.argv[1]
    exec(Path(f'{dir_name}/config.cfg').read_text(encoding="utf8"), {}, config)

    num_layers = int(config['num_layers'])
    hidden_size = int(config['hidden_size'])
    dropout_p = float(config['dropout_p'])
    learning_rate = float(config['learning_rate'])

    device = 'cuda'
    
    # Set seed
    set_seed(42)

    # Load datasets from pickle file
    data = '/work/users/s/m/smyersn/elston/projects/gillespie/data/train_val_datasets_big.pkl'
    with open(data, 'rb') as f:
        train_dataset, val_dataset = pickle.load(f)
    
    train_dataset_normalized = normalize_datasets(train_dataset, train_dataset)
    val_dataset_normalized = normalize_datasets(val_dataset, train_dataset)
    
    # Define batch size
    batch_size = 2048

    train_loader = DataLoader(train_dataset_normalized, batch_size=batch_size, shuffle=True, 
                            collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset_normalized, batch_size=batch_size, shuffle=False, 
                            collate_fn=collate_fn)

    model = lstm(num_layers=num_layers, hidden_size=hidden_size,
                                dropout_p=dropout_p)
    
    # model = cnn(out_channels=hidden_size, dropout_p=dropout_p)
    model.to(device)

    os.makedirs(f'{dir_name}/figs/', exist_ok=True)
    
    # training_sigs = next(iter(train_loader))[0][0].cpu().numpy()
    # validation_sigs = next(iter(val_loader))[0][0].cpu().numpy()
    # training_labels = next(iter(train_loader))[0][1].cpu().numpy()
    # validation_labels = next(iter(val_loader))[0][1].cpu().numpy()
    
    # i=0
    # for train_batch, val_batch in zip(train_loader, val_loader):
    #     train_sequences, train_labels, train_lengths = train_batch
    #     val_sequences, val_labels, val_lengths = val_batch
        
    #     training_sigs = train_sequences[0, :train_lengths[0], :].cpu().numpy()
    #     validation_sigs = val_sequences[0, :val_lengths[0], :].cpu().numpy()
    #     training_labels = train_labels[0, :train_lengths[0]].cpu().numpy()
    #     validation_labels = val_labels[0, :val_lengths[0]].cpu().numpy()
        
    #     print(f'training_sigs: {training_sigs}')
    #     print(f'training_labels: {training_labels}')
    #     print(f'validation_sigs: {validation_sigs}')
    #     print(f'validation_labels: {validation_labels}')

    #     fig, axs = plt.subplots(1, 2, figsize=(15, 5))

    #     # Plot state over time
    #     axs[0].plot(training_sigs[:, 0], linestyle='--', label='Training long', color='blue')
    #     axs[0].plot(training_sigs[:, 1], label='Training short', color='blue')
    #     axs[0].plot(validation_sigs[:, 0], linestyle='--', label='Validation long', color='red')
    #     axs[0].plot(validation_sigs[:, 1], label='Validation short', color='red')

    #     # Add labels and title
    #     axs[0].set_xlabel('Time')
    #     axs[0].set_ylabel('Normalized intensity')
    #     axs[0].set_ylim([-1, 2])
    #     axs[0].legend()
        
    #     # Plot state over time
    #     axs[1].plot(training_labels, label='Training labels', color='blue')
    #     axs[1].plot(validation_labels, label='Validation labels', color='red')

    #     # Add labels and title
    #     axs[1].set_xlabel('Time')
    #     axs[1].set_ylabel('State')
    #     axs[1].set_ylim([-0.1, 1.1])
    #     axs[1].legend()
        
    #     # Save
    #     plt.savefig(f'{dir_name}/figs/training_validation_data_{i}.png')
    #     plt.close()
    #     i+=1

    # Define optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCELoss(reduction='none')  # Binary Cross-Entropy Loss

    # Create lists to store losses
    training_losses = []
    validation_losses = []

    # Create class for early stopping
    early_stopping = EarlyStopping(patience=100, path=f'{dir_name}/lstm_weights.pth')

    print("Training start time:", datetime.now(), flush=True)

    # Training loop
    num_epochs = 10000
    for epoch in range(num_epochs):
        model.train()
        for batch in train_loader:
            sequences, labels, lengths = batch
            
            # Forward pass
            outputs = model(sequences.float().to(device), lengths)
            
            # Compute loss
            loss = criterion(outputs.squeeze(-1).to(device), 
                            labels.float().to(device))
            
            pad_mask = torch.arange(
                lengths.max()).expand(len(lengths), lengths.max()).to(device) < lengths.unsqueeze(1).to(device)
                
            loss = (loss * pad_mask).sum() / pad_mask.sum()
            
            # Backpropagation and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 100 == 0:
            for i in range(5):
                output = outputs[i, :lengths[i]].cpu().squeeze().detach().numpy()
                label = labels[i, :lengths[i]].cpu().detach().numpy()
                
                plt.figure(figsize=(10, 6))
                plt.plot(output, 'k-', label='LSTM Ouput')  # 'b-' for blue line
                plt.plot(np.rint(output), 'b-', label='LSTM Ouput Rounded')  # 'b-' for blue line
                plt.plot(label, 'r-', label='True Labels')  # 'r-' for red line

                # Calculate loss
                packed_loss = criterion(outputs[i].cpu().squeeze(), labels[i].cpu()).mean()
                unpacked_loss = criterion(torch.from_numpy(output), torch.from_numpy(label)).mean()
                
                # Add title and labels
                plt.title(f'Packed: {round(float(packed_loss), 3)}, Unpacked: {round(float(unpacked_loss), 3)}')
                plt.xlabel('Time')
                plt.ylabel('State')
                plt.ylim([-0.1, 1.1])

                # Add legend
                plt.legend()
                
                # Save
                plt.savefig(f'{dir_name}/figs/training_epoch_{epoch}_ex_{i}.png')
                
                plt.close()
        
        # Validation loop
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                sequences, labels, lengths = batch
                outputs = model(sequences.float().to(device), lengths)
                one_val_loss = criterion(outputs.squeeze(-1).to(device),
                                    labels.float().to(device))
                
                pad_mask = torch.arange(
                    lengths.max()).expand(len(lengths), lengths.max()).to(device) < lengths.unsqueeze(1).to(device)
                    
                one_val_loss = (one_val_loss * pad_mask).sum() / pad_mask.sum()
                
                val_loss += one_val_loss

                
        if epoch % 100 == 0:
            for i in range(5):
                output = outputs[i, :lengths[i]].cpu().squeeze().detach().numpy()
                label = labels[i, :lengths[i]].cpu().detach().numpy()
                
                plt.figure(figsize=(10, 6))
                plt.plot(output, 'k-', label='LSTM Ouput')  # 'b-' for blue line
                plt.plot(np.rint(output), 'b-', label='LSTM Ouput Rounded')  # 'b-' for blue line
                plt.plot(label, 'r-', label='True Labels')  # 'r-' for red line

                # Calculate loss
                padded_loss = criterion(outputs[i].cpu().squeeze(), labels[i].cpu()).mean()
                unpadded_loss = criterion(torch.from_numpy(output), torch.from_numpy(label)).mean()
                
                # Add title and labels
                plt.title(f'Padded: {round(float(padded_loss), 3)}, Unpadded: {round(float(unpadded_loss), 3)}')
                plt.xlabel('Time')
                plt.ylabel('State')
                plt.ylim([-0.1, 1.1])

                # Add legend
                plt.legend()
                        
                # Save
                plt.savefig(f'{dir_name}/figs/validation_epoch_{epoch}_ex_{i}.png')
                
                plt.close()

        # Check early stopping condition
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered", flush=True)
            break
        
        # Print epoch information
        print(f'Epoch {epoch+1}/{num_epochs}, Training Loss: {loss.item()}, Validation Loss: {val_loss/len(val_loader)}', flush=True)
        training_losses.append(loss.item())
        validation_losses.append(val_loss.item()/len(val_loader))

    print("Training end time:", datetime.now(), flush=True)

    # Plot loss curves
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(training_losses)), training_losses, 'b-', label='Training Loss')  # 'b-' for blue line
    plt.plot(range(len(validation_losses)), validation_losses, 'r-', label='Validation Loss')  # 'r-' for red line

    # Add title and labels
    plt.title('Loss Curves')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.ylim(0, 1)

    # Add legend
    plt.legend()

    # Show the plot
    plt.savefig(f'{dir_name}/loss_curves.png')
    
    plt.close()