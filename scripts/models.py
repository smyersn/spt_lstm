import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F

class lstm(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=3, dropout_p=0):
        super(lstm, self).__init__()
        self.lstm = nn.LSTM(input_size, 
                            hidden_size, 
                            num_layers,
                            dropout=dropout_p if num_layers > 1 else 0, 
                            batch_first=True, 
                            bidirectional=True)
        
        self.dropout = nn.Dropout(p=dropout_p)
        
        self.fc = nn.Linear(2*hidden_size, 1)
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, lengths):
        # Pack the padded sequences
        packed_input = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = self.lstm(packed_input)
        
        # Unpack the sequences
        lstm_out, _ = pad_packed_sequence(packed_output, batch_first=True)

        # Dropout before fully connected layer
        out = self.dropout(lstm_out)
        
        # Apply fully connected layer
        out = self.fc(lstm_out)

        # Apply sigmoid to predict state
        out = self.sigmoid(out)

        return out
    
class lstm_grl(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=3, lambda_=1, 
                 dropout_p=0):
        super(lstm_grl, self).__init__()
                
        self.lstm = nn.LSTM(input_size, 
                            hidden_size, 
                            num_layers,
                            dropout=dropout_p if num_layers > 1 else 0, 
                            batch_first=True, 
                            bidirectional=True)
        
        self.dropout = nn.Dropout(p=dropout_p)
                
        self.track_classifier = nn.Sequential(
            nn.Linear(2*hidden_size, 1),
            nn.Sigmoid())

        self.domain_classifier = nn.Sequential(
            GradientReversalLayer(lambda_),
            nn.Linear(2*hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_size, 1),  # Binary domain classification
            nn.Sigmoid())
        
    def forward(self, x, lengths):
        # Pack the padded sequences
        packed_input = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = self.lstm(packed_input)
        
        # Unpack the sequences
        lstm_out, _ = pad_packed_sequence(packed_output, batch_first=True)
        
        # Dropout before fully connected layer
        features = self.dropout(lstm_out)

        # Track classification with FCL
        state_prediction = self.track_classifier(features)

        # Domain classification through GRL
        pooled_features = torch.mean(features, dim=1)
        domain_prediction = self.domain_classifier(pooled_features)

        return state_prediction, domain_prediction

class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x

    @staticmethod
    def backward(ctx, grad_output):
        lambda_ = ctx.lambda_
        return -lambda_ * grad_output, None

class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super(GradientReversalLayer, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)
    
class cnn(nn.Module):
    def __init__(self, out_channels=16, dropout_p=0):
        super(cnn, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=2, out_channels=out_channels, kernel_size=3, padding=1)
        # self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        
        self.dropout = nn.Dropout(p=dropout_p)
        
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
                
    def forward(self, x, lengths):
        # Assuming input x is of shape (batch_size, time_steps, features), we need
        # to rearrange to (batch_size, features, time_steps) for Conv1d
        x = x.permute(0, 2, 1)
        
        # Apply convolutional layers with ReLU activation and max pooling
        x = F.relu(self.conv1(x))
        x = self.maxpool(x)
        
        # x = F.relu(self.conv2(x))
        # x = F.max_pool1d(x, kernel_size=2)
                
        # Average pooling across time dimension to reduce dimensionality
        x = torch.mean(x, dim=1)
        
        # Dropout before fully connected layer
        x = self.dropout(x)

        # Sigmoid activation for binary classification
        x = torch.sigmoid(x)

        return x