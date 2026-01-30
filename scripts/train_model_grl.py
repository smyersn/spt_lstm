import sys, os
file_dir = os.path.dirname(os.path.realpath(__file__))
repo_start = f'{file_dir}/../'
sys.path.append(repo_start)

from pathlib import Path
from datetime import datetime
import numpy as np
import pickle
import scipy.io
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split

from models import lstm_grl
from data_augmentation import normalize_dataset, standardize_dataset
from generate_train_val_datasets import TimeSeriesDataset
from analysis import plot_lstm_io, plot_training_curves_grl, calculate_metrics, calculate_roc
from utils import set_seed, EarlyStopping, collate_fn   

### SET PARAMETERS
# Load LSTM parameters from config file
config = {}
dir_name = sys.argv[1]
exec(Path(f'{dir_name}/config.cfg').read_text(encoding="utf8"), {}, config)

datasets_source = str(config['datasets_source'])
num_layers = int(config['num_layers'])
hidden_size = int(config['hidden_size'])
dropout_p = float(config['dropout_p'])
learning_rate = float(config['learning_rate'])

# Training parameters
batch_size = 512
num_epochs = 10000

# Set path to train/val/test datasets
datasets_target = '/work/users/s/m/smyersn/elston/projects/gillespie/data/train_val_datasets/datasets_wt_target.pkl'

# Define method of data augmentation
augment = standardize_dataset
# augment = normalize_dataset

# Set device and seed
device = 'cpu'
set_seed(42)



### LOAD AND FORMAT DATA
with open(datasets_source, 'rb') as f:
    train_dataset_source, val_dataset_source, test_dataset_source = pickle.load(f)
with open(datasets_target, 'rb') as f:
    train_dataset_target, val_dataset_target, test_dataset_target = pickle.load(f)
    
train_size = len(train_dataset_target)
val_size = len(val_dataset_target)
test_size = len(test_dataset_target)

# Take subsets so source datasets are same length as target datasets
train_dataset_subset_source = Subset(TimeSeriesDataset(
    train_dataset_source.dataset.data[:train_size], 
    train_dataset_source.dataset.labels[:train_size]), range(train_size))

val_dataset_subset_source = Subset(TimeSeriesDataset(
    val_dataset_source.dataset.data[:val_size], 
    val_dataset_source.dataset.labels[:val_size]), range(val_size))

test_dataset_subset_source = Subset(TimeSeriesDataset(
    test_dataset_source.dataset.data[:test_size], 
    test_dataset_source.dataset.labels[:test_size]), range(test_size))

# Augment datasets
train_dataset_augmented_source = augment(train_dataset_subset_source, train_dataset_subset_source)
val_dataset_augmented_source = augment(val_dataset_subset_source, train_dataset_subset_source)
test_dataset_augmented_source = augment(test_dataset_subset_source, train_dataset_subset_source)

train_dataset_augmented_target = augment(train_dataset_target, train_dataset_subset_source)
val_dataset_augmented_target = augment(val_dataset_target, train_dataset_subset_source)
test_dataset_augmented_target = augment(test_dataset_target, train_dataset_subset_source)
            
# Create data loaders for train/val datasets
train_loader_source = DataLoader(train_dataset_augmented_source, batch_size=batch_size,
                                 shuffle=True, collate_fn=collate_fn)
val_loader_source = DataLoader(val_dataset_augmented_source, batch_size=batch_size, 
                               shuffle=False, collate_fn=collate_fn)
test_loader_source = DataLoader(test_dataset_augmented_source, 
                                batch_size=len(test_dataset_augmented_source), 
                               shuffle=False, collate_fn=collate_fn)

train_loader_target = DataLoader(train_dataset_augmented_target, batch_size=batch_size,
                                 shuffle=True, collate_fn=collate_fn)
val_loader_target = DataLoader(val_dataset_augmented_target, batch_size=batch_size, 
                               shuffle=False, collate_fn=collate_fn)
test_loader_target = DataLoader(test_dataset_augmented_target, 
                                batch_size=len(test_dataset_augmented_target), 
                               shuffle=False, collate_fn=collate_fn)



### TRAINING
# Instantiate model w/ config params, move to device
model = lstm_grl(num_layers=num_layers, hidden_size=hidden_size,
                            dropout_p=dropout_p)

model.to(device)

# Define optimizer and loss function
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
state_criterion = nn.BCELoss(reduction='none')  # Binary Cross-Entropy Loss
# domain_criterion = nn.CrossEntropyLoss()
domain_criterion = nn.BCELoss()

# Create lists to store losses and accuracies
training_losses = []
training_state_losses = []
training_domain_losses = []

validation_losses = []
validation_state_losses = []
validation_domain_losses = []

training_accs = []
validation_accs = []

# Create class for early stopping
early_stopping = EarlyStopping(patience=100, path=f'{dir_name}/lstm_weights.pth')

print("Training start time:", datetime.now(), flush=True)

for epoch in range(num_epochs):
    model.train()
    train_source_iter = iter(train_loader_source)
    train_target_iter = iter(train_loader_target)

    for batch in range(len(train_loader_source)):
        # Get source data batch
        source_batch = next(train_source_iter, None)
        
        if source_batch is None:
            break
        
        sequences_source, labels_source, lengths_source = source_batch

        # Forward pass
        state_prediction_source, domain_prediction_source = model(sequences_source.float().to(device), lengths_source)

        # Compute state loss for source
        state_loss = state_criterion(state_prediction_source.squeeze(-1).to(device), 
                        labels_source.float().to(device))
        
        pad_mask = torch.arange(
            lengths_source.max()).expand(len(lengths_source), lengths_source.max()).to(device) < lengths_source.unsqueeze(1).to(device)
            
        train_state_loss = (state_loss * pad_mask).sum() / pad_mask.sum()
        
        # Get target data batch
        target_batch = next(train_target_iter, None)
        
        if target_batch is None:
            break
        
        sequences_target, lengths_target = target_batch

        # Forward pass
        _, domain_prediction_target = model(sequences_target.float().to(device), lengths_target)
        
        # Compute domain loss for source and target
        domain_labels_source = torch.zeros(len(sequences_source), device=device)
        domain_labels_target = torch.ones(len(sequences_target), device=device)
        domain_loss_source = domain_criterion(domain_prediction_source.flatten(), domain_labels_source)
        domain_loss_target = domain_criterion(domain_prediction_target.flatten(), domain_labels_target)
        train_domain_loss = domain_loss_source + domain_loss_target
        
        # Calculate total loss
        train_loss = train_state_loss + train_domain_loss
        
        # Calculate accuracy
        train_acc = calculate_metrics(torch.round(state_prediction_source.squeeze()), labels_source.to(device), pad_mask.to(device), 0.5)[2]
        
        # Calculate domain accuracy
        predicted_labels = (torch.cat((domain_prediction_source, domain_prediction_target)) >= 0.5).long()
        train_acc_domain = (predicted_labels == torch.cat((domain_labels_source, domain_labels_target))).float().mean().item()
                
        # Backpropagation and optimization
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()
        
    # Validation loop
    model.eval()
    val_source_iter = iter(val_loader_source)
    val_target_iter = iter(val_loader_target)
    val_loss = 0
    val_state_loss = 0
    val_domain_loss = 0
    val_acc = 0
    val_acc_domain = 0
    
    with torch.no_grad():
        for batch in range(len(val_loader_source)):
            # Get source data batch
            source_batch = next(val_source_iter, None)
            
            if source_batch is None:
                break
            
            sequences_source, labels_source, lengths_source = source_batch

            # Forward pass
            state_prediction_source, domain_prediction_source = model(sequences_source.float().to(device), lengths_source)

            # Compute state loss for source
            state_loss = state_criterion(state_prediction_source.squeeze(-1).to(device), 
                            labels_source.float().to(device))
            
            pad_mask = torch.arange(
                lengths_source.max()).expand(len(lengths_source), lengths_source.max()).to(device) < lengths_source.unsqueeze(1).to(device)
                
            batch_val_state_loss = (state_loss * pad_mask).sum() / pad_mask.sum()
            
            # Get target data batch
            target_batch = next(val_target_iter, None)
            
            if target_batch is None:
                break

            sequences_target, lengths_target = target_batch

            # Forward pass
            _, domain_prediction_target = model(sequences_target.float().to(device), lengths_target)
            
            # Compute domain loss for source and target
            domain_labels_source = torch.zeros(len(sequences_source), device=device)
            domain_labels_target = torch.ones(len(sequences_target), device=device)
            domain_loss_source = domain_criterion(domain_prediction_source.flatten(), domain_labels_source)
            domain_loss_target = domain_criterion(domain_prediction_target.flatten(), domain_labels_target)
            batch_val_domain_loss = domain_loss_source + domain_loss_target

            # Calculate total loss
            batch_val_loss = batch_val_state_loss + batch_val_domain_loss
   
            val_loss += batch_val_loss
            val_state_loss += batch_val_state_loss
            val_domain_loss += batch_val_domain_loss
           
            # Calculate accuracy
            batch_val_acc = calculate_metrics(torch.round(state_prediction_source.squeeze()), labels_source.to(device), pad_mask.to(device), 0.5)[2]
         
            val_acc += batch_val_acc

            # Calculate domain accuracy
            predicted_labels = (torch.cat((domain_prediction_source, domain_prediction_target)) >= 0.5).long()
            batch_val_acc_domain = (predicted_labels == torch.cat((domain_labels_source, domain_labels_target))).float().mean().item()
            val_acc_domain += batch_val_acc_domain

    # Check early stopping condition
    early_stopping(val_loss, model)
    if early_stopping.early_stop:
        print("Early stopping triggered", flush=True)
        break
    
    # Print epoch information
    print(f'''Epoch {epoch+1}/{num_epochs}
          Training Loss: {train_loss.item()}, State Loss: {train_state_loss.item()}, Domain Loss: {train_domain_loss.item()}, Domain Acc: {train_acc_domain}
          Validation Loss: {val_loss/len(val_loader_source)}, State Loss: {val_state_loss.item()/len(val_loader_source)}, Domain Loss: {val_domain_loss.item()/len(val_loader_source)}, Domain Acc: {val_acc_domain/len(val_loader_source)}\n''', 
          flush=True)
    
    training_losses.append(train_loss.item())
    training_state_losses.append(train_state_loss.item())
    training_domain_losses.append(train_domain_loss.item())
    validation_losses.append(val_loss.item()/len(val_loader_source))
    validation_state_losses.append(val_state_loss.item()/len(val_loader_source))
    validation_domain_losses.append(val_domain_loss.item()/len(val_loader_source))
    training_accs.append(train_acc.item())
    validation_accs.append(val_acc.item()/len(val_loader_source))

print("Training end time:", datetime.now(), flush=True)    

# Generate training curves (loss and accuracy)
plot_training_curves_grl(
    training_losses, training_state_losses, training_domain_losses, 
    validation_losses, validation_state_losses, validation_domain_losses,
    training_accs, validation_accs, dir_name)



### CALCULATE METRICS FOR VALIDATION DATASET
# Load final model weights
weights = f'{dir_name}/lstm_weights.pth'
model.load_state_dict(torch.load(weights, map_location=torch.device('cuda')))
model.to(device)

# Test final model performance on entire validation set
roc_loader = DataLoader(val_dataset_augmented_source,
                        batch_size=len(val_dataset_augmented_source), 
                        shuffle=False, collate_fn=collate_fn)

roc_source_iter = iter(roc_loader)

with torch.no_grad():
    for batch in range(len(roc_loader)):
        # Get source data batch
        source_batch = next(roc_source_iter, None)
        sequences_source, labels_source, lengths_source = source_batch
        state_prediction, domain_prediction = model(sequences_source.float().to(device), lengths_source)
                
        pad_mask = torch.arange(
            lengths_source.max()).expand(len(lengths_source), lengths_source.max()).to(device) < lengths_source.unsqueeze(1).to(device)

# Calculate ROC and determine best threshold
threshold, tpr, fpr = calculate_roc(labels_source.cpu(), state_prediction.cpu(), pad_mask.cpu(), dir_name)

print("\nBest threshold by Youden's J:", threshold)
print(f'Best TPR: {tpr:.4f}, Best FPR: {fpr:.4f}')



### CHECK PERFORMANCE ON TEST DATASET
# Evaluate performance on test dataset
model.eval()
test_source_iter = iter(test_loader_source)

with torch.no_grad():
    for batch in range(len(test_loader_source)):
        # Get source data batch
        source_batch = next(test_source_iter, None)
        sequences_source, labels_source, lengths_source = source_batch
        state_prediction, domain_prediction = model(sequences_source.float().to(device), lengths_source)
                
        pad_mask = torch.arange(
            lengths_source.max()).expand(len(lengths_source), lengths_source.max()).to(device) < lengths_source.unsqueeze(1).to(device)
        
# Calculate metrics                              
counts, rates, accuracy = calculate_metrics(state_prediction.squeeze(), labels_source.to(device), pad_mask.to(device), threshold)

print(f'\nTest statistics:')
print(f'Test TP, FP, TN, FN counts: {counts}')
print(f'Test TPR, FPR, TNR, FNR counts: {rates}')
print(f'Test accuracy: {accuracy}')


# Create figures showing performance on test set
os.makedirs(f'{dir_name}/figs/', exist_ok=True)

for i in range(100):
    input = sequences_source[i, :lengths_source[i], :].cpu().detach().numpy()
    output = state_prediction[i, :lengths_source[i]].cpu().squeeze().detach().numpy()
    label = labels_source[i, :lengths_source[i]].cpu().detach().numpy()
    transitions = [i - 1 for i in range(1, len(label)) if label[i] != label[i - 1]]

    plot_lstm_io(input, output, label, threshold, transitions,
                    f'{dir_name}/figs/test_ex_{i}')  
