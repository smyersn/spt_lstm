import sys, os
file_dir = os.path.dirname(os.path.realpath(__file__))
repo_start = f'{file_dir}/../'
sys.path.append(repo_start)

from pathlib import Path
from datetime import datetime
import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from models import lstm 
from data_augmentation import normalize_dataset, standardize_dataset
from generate_train_val_datasets import TimeSeriesDataset
from analysis import plot_lstm_preds, plot_training_curves, calculate_metrics, calculate_roc
from utils import set_seed, EarlyStopping, collate_fn   

### SET PARAMETERS
# Load LSTM parameters from config file
config = {}
dir_name = sys.argv[1]
exec(Path(f'{dir_name}/config.cfg').read_text(encoding="utf8"), {}, config)

datasets = str(config['datasets'])
num_layers = int(config['num_layers'])
hidden_size = int(config['hidden_size'])
dropout_p = float(config['dropout_p'])
learning_rate = float(config['learning_rate'])

# Training parameters
batch_size = 512
num_epochs = 1000

# Define method of data augmentation
augment = standardize_dataset
# augment = normalize_dataset

# Set device and seed
device = 'cuda'
set_seed(42)



### TRAINING
# Load train/val datasets from pickle file
with open(datasets, 'rb') as f:
    train_dataset, val_dataset, test_dataset = pickle.load(f)

train_dataset_augmented = augment(train_dataset, train_dataset)
val_dataset_augmented = augment(val_dataset, train_dataset)
test_dataset_augmented = augment(test_dataset, train_dataset)

# Create data loaders for train/val datasets
train_loader = DataLoader(train_dataset_augmented, batch_size=batch_size, shuffle=True, 
                        collate_fn=collate_fn)
val_loader = DataLoader(val_dataset_augmented, batch_size=batch_size, shuffle=False, 
                        collate_fn=collate_fn)
test_loader = DataLoader(test_dataset_augmented, 
                         batch_size=len(test_dataset_augmented), 
                         shuffle=False, collate_fn=collate_fn)

# Instantiate model w/ config params, move to device
model = lstm(num_layers=num_layers, hidden_size=hidden_size,
                            dropout_p=dropout_p)

model.to(device)

# Define optimizer and loss function
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.BCELoss(reduction='none')  # Binary Cross-Entropy Loss

# Create lists to store losses and accuracies
training_losses = []
validation_losses = []

training_accs = []
validation_accs = []

# Create class for early stopping
early_stopping = EarlyStopping(patience=10, path=f'{dir_name}/lstm_weights.pth')

print("Training start time:", datetime.now(), flush=True)

# Training loop
for epoch in range(num_epochs):
    model.train()
    for batch in train_loader:
        sequences, labels, lengths = batch
        
        # Forward pass
        outputs = model(sequences.float().to(device), lengths)
        
        # Compute loss
        train_loss = criterion(outputs.squeeze(-1).to(device), 
                        labels.float().to(device))
        
        pad_mask = torch.arange(
            lengths.max()).expand(len(lengths), lengths.max()).to(device) < lengths.unsqueeze(1).to(device)
            
        train_loss = (train_loss * pad_mask).sum() / pad_mask.sum()

        # Calculate accuracy
        train_acc = calculate_metrics(torch.round(outputs.squeeze()), labels.to(device), pad_mask.to(device))[2]
        
        # Backpropagation and optimization
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()
                                    
    # Validation loop
    model.eval()
    val_loss = 0
    val_acc = 0
    
    with torch.no_grad():
        for batch in val_loader:
            sequences, labels, lengths = batch
            outputs = model(sequences.float().to(device), lengths)
            batch_val_loss = criterion(outputs.squeeze(-1).to(device),
                                labels.float().to(device))
            
            pad_mask = torch.arange(
                lengths.max()).expand(len(lengths), lengths.max()).to(device) < lengths.unsqueeze(1).to(device)
                
            batch_val_loss = (batch_val_loss * pad_mask).sum() / pad_mask.sum()
            
            val_loss += batch_val_loss
            
            # Calculate accuracy
            batch_val_acc = calculate_metrics(torch.round(outputs.squeeze()), labels.to(device), pad_mask.to(device))[2]
            
            val_acc += batch_val_acc
            
    # Check early stopping condition
    early_stopping(val_loss, model)
    if early_stopping.early_stop:
        print("Early stopping triggered", flush=True)
        break
    
    # Print epoch information
    print(f'Epoch {epoch+1}/{num_epochs}, Training Loss: {train_loss.item()}, Validation Loss: {val_loss/len(val_loader)}', flush=True)
    training_losses.append(train_loss.item())
    validation_losses.append(val_loss.item()/len(val_loader))
    training_accs.append(train_acc.item())
    validation_accs.append(val_acc.item()/len(val_loader))

print("Training end time:", datetime.now(), flush=True)    

# Generate training curves (loss and accuracy)
plot_training_curves(training_losses, validation_losses, dir_name)



### CALCULATE ROC WITH VALIDATION DATASET
# Load final model weights
weights = f'{dir_name}/lstm_weights.pth'
model.load_state_dict(torch.load(weights, map_location=torch.device('cuda')))
model.to(device)

# Test final model performance on entire validation set
roc_loader = DataLoader([val_dataset_augmented[i] for i in range(100000)],
                        batch_size=100000, 
                        shuffle=False, collate_fn=collate_fn)

with torch.no_grad():
    for batch in roc_loader:
        sequences, labels, lengths = batch
        outputs = model(sequences.float().to(device), lengths)
                
        pad_mask = torch.arange(
            lengths.max()).expand(len(lengths), lengths.max()).to(device) < lengths.unsqueeze(1).to(device)

# Calculate ROC and determine best threshold
threshold, tpr, fpr = calculate_roc(labels.cpu(), outputs.cpu(), pad_mask.cpu(), dir_name)

print("\nBest threshold by Youden's J:", threshold)
print(f'Best TPR: {tpr:.4f}, Best FPR: {fpr:.4f}')



### CHECK PERFORMANCE ON TEST DATASET
# Evaluate performance on test dataset
model.eval()

with torch.no_grad():
    for batch in test_loader:
        sequences, labels, lengths = batch
        outputs = model(sequences.float().to(device), lengths)
        batch_val_loss = criterion(outputs.squeeze(-1).to(device),
                            labels.float().to(device))
        
        pad_mask = torch.arange(
            lengths.max()).expand(len(lengths), lengths.max()).to(device) < lengths.unsqueeze(1).to(device)
            
        batch_val_loss = (batch_val_loss * pad_mask).sum() / pad_mask.sum()
        
        test_loss =  batch_val_loss
        
# Calculate metrics                              
counts, rates, accuracy = calculate_metrics((outputs >= threshold).float().squeeze(), labels.to(device), pad_mask.to(device))

print(f'\nTest statistics:')
print(f'Test Loss: {test_loss}')
print(f'Test TP, FP, TN, FN counts: {counts}')
print(f'Test TPR, FPR, TNR, FNR counts: {rates}')
print(f'Test accuracy: {accuracy}')


# Create figures showing performance on test set
os.makedirs(f'{dir_name}/figs/', exist_ok=True)

for i in range(250):
    input = test_dataset.dataset.data[i].cpu().detach().numpy()
    output = (outputs[i, :lengths[i]] >= threshold).float().cpu().squeeze().detach().numpy()

    plot_lstm_preds(input, output, f'{dir_name}/figs/test_ex_{i}')  
    
    
