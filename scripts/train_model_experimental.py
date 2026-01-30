import sys, os
file_dir = os.path.dirname(os.path.realpath(__file__))
repo_start = f'{file_dir}/../'
sys.path.append(repo_start)

from pathlib import Path
from datetime import datetime
import numpy as np
import pickle
import torch
import scipy.io
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from models import lstm 
from data_augmentation import normalize_dataset, standardize_dataset
from generate_train_val_datasets import TimeSeriesDataset
from analysis import plot_lstm_io, plot_lstm_preds, plot_training_curves, calculate_metrics, calculate_roc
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
        
        # Backpropagation and optimization
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()
                                    
    # Validation loop
    model.eval()
    val_loss = 0
    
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
                        
    # Check early stopping condition
    early_stopping(val_loss, model)
    if early_stopping.early_stop:
        print("Early stopping triggered", flush=True)
        break
    
    # Print epoch information
    print(f'Epoch {epoch+1}/{num_epochs}, Training Loss: {train_loss.item()}, Validation Loss: {val_loss/len(val_loader)}', flush=True)
    training_losses.append(train_loss.item())
    validation_losses.append(val_loss.item()/len(val_loader))

print("Training end time:", datetime.now(), flush=True)    

# Generate training curves (loss and accuracy)
plot_training_curves(training_losses, validation_losses, dir_name)



### CALCULATE ROC WITH VALIDATION DATASET
# Load final model weights
weights = f'{dir_name}/lstm_weights.pth'
model.load_state_dict(torch.load(weights, map_location=torch.device('cuda')))
model.to(device)

# Test final model performance on entire validation set
roc_loader = DataLoader(val_dataset_augmented,
                        batch_size=len(val_dataset_augmented), 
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
            
        test_loss = (batch_val_loss * pad_mask).sum() / pad_mask.sum()
        
        outputs_threshold = (outputs[pad_mask] >= threshold).float().detach().cpu().numpy()
        labels_np = (labels.to(device)[pad_mask]).unsqueeze(1).float().detach().cpu().numpy()
        sequences_np = (sequences.to(device)[pad_mask]).float().detach().cpu().numpy()
               
        # Split preds to get output sequences
        split_indices = np.cumsum(lengths)[:-1]  # Cumulative sum, omit last value
        outputs_threshold_seqs = np.split(outputs_threshold, split_indices)    
                
correct_lstm_pred_count = (labels_np == outputs_threshold).sum()
lstm_accuracy = correct_lstm_pred_count / len(outputs_threshold)

activity_lstm = np.count_nonzero(outputs_threshold == 1) / len(outputs_threshold)

transitions = []
total_length = 0

for seq in outputs_threshold_seqs:
    index_differences = np.diff(seq.flatten())
    transition_count = np.count_nonzero(index_differences)
    transitions.append(transition_count)
    
    total_length += len(seq)

av_transitions_lstm = sum(transitions) / len(transitions)
transition_prob = np.sum(transitions) / total_length
        
# Calculate metrics                    
counts, rates, accuracy = calculate_metrics(outputs.squeeze(-1), labels.to(device), pad_mask)

print(f'\nTest statistics:')
print(f'Test Loss: {test_loss}')
print(f'Test TPR, FPR, TNR, FNR counts: {rates}')
print(f'LSTM accuracy: {lstm_accuracy}')
print(f'Percent active: {activity_lstm*100:.1f}%')
print(f'Ave. transitions: {av_transitions_lstm:.2f} transitions/sim')
print(f'Transition prob.: {transition_prob*100:.2f}%')



### CHECK PERFORMANCE ON EXPERIMENTAL TRACKS
parent_dir = '/work/users/s/m/smyersn/elston/projects/gillespie/data/cell_tracks/low_laser_tracks'
conditions = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]

# WITHHOLDING 2 FROM CA AND 14 FROM CA, WT, and NC FOR TESTING!
selected_ca_cells = [2]
selected_nc_cells = [14]

# Create dictionary dynamically
track_dict = {}

# Gather short and long signals for all cells for each condition
for condition in conditions:
    condition_long_short = []
    condition_x_coords = []
    condition_y_coords = []
    
    cells = os.listdir(f'{parent_dir}/{condition}')
   
    #Iterate only over selected cells 
    if condition == 'G12V':
        idxs = selected_ca_cells
        
    elif condition == 'WT':
        idxs = range(len(cells))[-1:]
        
    elif condition == 'mCBD-T17N':
        idxs = selected_nc_cells
    
    # idxs = range(len(cells))    
    for i in idxs:
        data = scipy.io.loadmat(f'{parent_dir}/{condition}/{cells[i]}')
        
        for i in range(len(data['SelectedTrackInfo'])):
            _len = len(data['SelectedTrackInfo'][i][0][7])
            if _len >= 5 and _len <= 250:
                condition_long_short.append(np.column_stack((data['SelectedTrackInfo'][i][0][7], data['SelectedTrackInfo'][i][0][8])))
                condition_x_coords.append(data['SelectedTrackInfo'][i][0][11][:, 0])
                condition_y_coords.append(data['SelectedTrackInfo'][i][0][12][:, 0])
                
    # Add data to dictionary      
    track_dict[condition] = {
        'tracks': condition_long_short,
        'x_coords': np.concatenate(condition_x_coords),
        'y_coords': np.concatenate(condition_y_coords)}
    
# Create loaders for tracks
ca_x = [torch.from_numpy(sim.astype(np.float32)) for sim in track_dict['G12V']['tracks']]
ca_dataset = TimeSeriesDataset(ca_x)
ca_subset = Subset(ca_dataset, range(len(ca_dataset)))
ca_augmented = augment(ca_subset, train_dataset)
ca_loader = DataLoader(ca_augmented, batch_size=len(ca_augmented), 
                         shuffle=False, collate_fn=collate_fn)

wt_x = [torch.from_numpy(sim.astype(np.float32)) for sim in track_dict['WT']['tracks']]
wt_dataset = TimeSeriesDataset(wt_x)
wt_subset = Subset(wt_dataset, range(len(wt_dataset)))
wt_augmented = augment(wt_subset, train_dataset)
wt_loader = DataLoader(wt_augmented, batch_size=len(wt_augmented), 
                         shuffle=False, collate_fn=collate_fn)

nc_x = [torch.from_numpy(sim.astype(np.float32)) for sim in track_dict['mCBD-T17N']['tracks']]
nc_dataset = TimeSeriesDataset(nc_x)
nc_subset = Subset(nc_dataset, range(len(nc_dataset)))
nc_augmented = augment(nc_subset, train_dataset)
nc_loader = DataLoader(nc_augmented, batch_size=len(nc_augmented), 
                         shuffle=False, collate_fn=collate_fn)

# Run inference on tracks
model.eval()

with torch.no_grad():
    for batch in ca_loader:
        ca_sequences, ca_lengths = batch
        ca_outputs = model(ca_sequences.float().to(device), ca_lengths)
        
        pad_mask = torch.arange(
        ca_lengths.max()).expand(len(ca_lengths), ca_lengths.max()).to(device) < ca_lengths.unsqueeze(1).to(device)

        ca_outputs_threshold = (ca_outputs[pad_mask] >= threshold).float().detach().cpu().numpy()
        
        # Split preds to get output sequences
        split_indices = np.cumsum(ca_lengths)[:-1]  # Cumulative sum, omit last value
        ca_outputs_threshold_seqs = np.split(ca_outputs_threshold, split_indices)
        
with torch.no_grad():
    for batch in wt_loader:
        wt_sequences, wt_lengths = batch
        wt_outputs = model(wt_sequences.float().to(device), wt_lengths)
        
        pad_mask = torch.arange(
        wt_lengths.max()).expand(len(wt_lengths), wt_lengths.max()).to(device) < wt_lengths.unsqueeze(1).to(device)
        
        wt_outputs_threshold = (wt_outputs[pad_mask] >= threshold).float().detach().cpu().numpy()

        # Split preds to get output sequences
        split_indices = np.cumsum(wt_lengths)[:-1]  # Cumulative sum, omit last value
        wt_outputs_threshold_seqs = np.split(wt_outputs_threshold, split_indices)

with torch.no_grad():
    for batch in nc_loader:
        nc_sequences, nc_lengths = batch
        nc_outputs = model(nc_sequences.float().to(device), nc_lengths)
        
        pad_mask = torch.arange(
        nc_lengths.max()).expand(len(nc_lengths), nc_lengths.max()).to(device) < nc_lengths.unsqueeze(1).to(device)
        
        nc_outputs_threshold = (nc_outputs[pad_mask] >= threshold).float().detach().cpu().numpy()
        
        # Split preds to get output sequences
        split_indices = np.cumsum(nc_lengths)[:-1]  # Cumulative sum, omit last value
        nc_outputs_threshold_seqs = np.split(nc_outputs_threshold, split_indices)

# Calculate activity for each condition
ca_activity = np.count_nonzero(ca_outputs_threshold == 1) / len(ca_outputs_threshold)
wt_activity = np.count_nonzero(wt_outputs_threshold == 1) / len(wt_outputs_threshold)
nc_activity = np.count_nonzero(nc_outputs_threshold == 1) / len(nc_outputs_threshold)

# Calculate number of transitions and transition probability for each condition
ca_transitions = []
wt_transitions = []
nc_transitions = []

ca_length = 0
wt_length = 0
nc_length = 0

for seq in ca_outputs_threshold_seqs:
    index_differences = np.diff(seq.flatten())
    transition_count = np.count_nonzero(index_differences)
    ca_transitions.append(transition_count)
    ca_length += len(seq)

for seq in wt_outputs_threshold_seqs:
    index_differences = np.diff(seq.flatten())
    transition_count = np.count_nonzero(index_differences)
    wt_transitions.append(transition_count)
    wt_length += len(seq)
    
for seq in nc_outputs_threshold_seqs:
    index_differences = np.diff(seq.flatten())
    transition_count = np.count_nonzero(index_differences)
    nc_transitions.append(transition_count)
    nc_length += len(seq)
    
ca_av_transitions_lstm = sum(ca_transitions) / len(ca_transitions)
wt_av_transitions_lstm = sum(wt_transitions) / len(wt_transitions)
nc_av_transitions_lstm = sum(nc_transitions) / len(nc_transitions)

ca_transition_prob = np.sum(ca_transitions) / ca_length
wt_transition_prob = np.sum(wt_transitions) / wt_length
nc_transition_prob = np.sum(nc_transitions) / nc_length

print(f'\nExperimental statistics:')
print(f'CA percent active: {ca_activity*100:.1f}%')
print(f'CA average transitions: {ca_av_transitions_lstm:.2f}')
print(f'CA transition prob.: {ca_transition_prob*100:.2f}%')

print(f'\nWT percent active: {wt_activity*100:.1f}%')
print(f'WT average transitions: {wt_av_transitions_lstm:.2f}')
print(f'WT transition prob.: {wt_transition_prob*100:.2f}%')

print(f'\nNC percent active: {nc_activity*100:.1f}%')
print(f'NC average transitions: {nc_av_transitions_lstm:.2f}')
print(f'NC transition prob.: {nc_transition_prob*100:.2f}%')



### Create figures showing performance on experimental tracks
os.makedirs(f'{dir_name}/figs/', exist_ok=True)

for i in range(250):
    input = wt_x[i].cpu().detach().numpy()
    output = wt_outputs_threshold_seqs[i]

    plot_lstm_preds(input, output, f'{dir_name}/figs/test_ex_{i}')  
    
fig, axes = plt.subplots(1, 3, figsize=(20 * 3, 20))  # 1 row, n columns of subplots

# Separate the coordinates based on the labels
x_ones = track_dict['G12V']['x_coords'][ca_outputs_threshold.flatten() == 1]
y_ones = track_dict['G12V']['y_coords'][ca_outputs_threshold.flatten() == 1]
x_zeros = track_dict['G12V']['x_coords'][ca_outputs_threshold.flatten() == 0]
y_zeros = track_dict['G12V']['y_coords'][ca_outputs_threshold.flatten() == 0]

# Plot the points
axes[0].scatter(x_ones, y_ones, color='red', s=1, label='Active')  # Plot 1s in blue
axes[0].scatter(x_zeros, y_zeros, color='blue', s=1, label='Inactive')  # Plot 0s in red

# Add labels and legend
axes[0].legend(fontsize=24)
axes[0].set_title('G12V', fontsize=24)

# Separate the coordinates based on the labels
x_ones = track_dict['WT']['x_coords'][wt_outputs_threshold.flatten() == 1]
y_ones = track_dict['WT']['y_coords'][wt_outputs_threshold.flatten() == 1]
x_zeros = track_dict['WT']['x_coords'][wt_outputs_threshold.flatten() == 0]
y_zeros = track_dict['WT']['y_coords'][wt_outputs_threshold.flatten() == 0]

# Plot the points
axes[1].scatter(x_ones, y_ones, color='red', s=1, label='Active')  # Plot 1s in blue
axes[1].scatter(x_zeros, y_zeros, color='blue', s=1, label='Inactive')  # Plot 0s in red

# Add labels and legend
axes[1].set_title('WT', fontsize=24)

# Separate the coordinates based on the labels
x_ones = track_dict['mCBD-T17N']['x_coords'][nc_outputs_threshold.flatten() == 1]
y_ones = track_dict['mCBD-T17N']['y_coords'][nc_outputs_threshold.flatten() == 1]
x_zeros = track_dict['mCBD-T17N']['x_coords'][nc_outputs_threshold.flatten() == 0]
y_zeros = track_dict['mCBD-T17N']['y_coords'][nc_outputs_threshold.flatten() == 0]

# Plot the points
axes[2].scatter(x_ones, y_ones, color='red', s=1, label='Active')  # Plot 1s in blue
axes[2].scatter(x_zeros, y_zeros, color='blue', s=1, label='Inactive')  # Plot 0s in red

# Add labels and legend
axes[2].set_title('mCDB-T17N', fontsize=24)

# Show the plot
plt.savefig(f'{dir_name}/figs/cell_coordinates.png')