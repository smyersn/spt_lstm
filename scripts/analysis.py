import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc    

def plot_lstm_io(input, output, threshold, file_name, label=None, transitions=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.plot(input[:, 0], 'k-', label='Long Channel')  # 'b-' for blue line
    ax1.plot(input[:, 1], 'b-', label='Short Channel')  # 'b-' for blue line
    
    if transitions:
        for idx in transitions:
            ax1.axvline(x=idx, color='gray', linestyle='--', label="Transition" if idx == transitions[0] else "")

    # Add title and labels
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Intensity')
    # ax1.set_ylim([-0.1, 1.1])

    # Add legend
    ax1.legend()

    ax2.plot(output, 'k-', label='LSTM Probability')  # 'b-' for blue line
    ax2.plot((output >= threshold).astype(float), 'b-', label='LSTM Classification')  # 'b-' for blue line
    if label: 
        ax2.plot(label, 'r-', label='True Labels')  # 'r-' for red line

    # Add title and labels
    ax2.set_xlabel('Time')
    ax2.set_ylabel('State')
    ax2.set_ylim([-0.1, 1.1])

    # Add legend
    ax2.legend()
    
    # Save
    plt.savefig(f'{file_name}.png')
    
    plt.close()
    
def plot_lstm_preds(input, lstm_output, file_name):
    fig, ax1 = plt.subplots(1, 1, figsize=(7, 6))

    long_line = ax1.plot(input[:, 0], 'r-', label='Long Channel')
    short_line = ax1.plot(input[:, 1], 'g-', label='Short Channel')
    
    # Add title and labels
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Intensity')
    ax1.set_ylim([0, 3000])

    ax2 = ax1.twinx()
    pred_line = ax2.step(lstm_output, 'k-', label='LSTM Prediction')
    ax2.set_ylim([-0.5, 1.5])
    
    # Create legend
    lines = [long_line[0], short_line[0], pred_line[0]]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc='lower right')

    # Save
    plt.savefig(f'{file_name}.png')
    plt.close()

def plot_training_curves(training_losses, validation_losses, dir_name):
       
    fig, (ax1) = plt.subplots(1, 1, figsize=(7, 6))

    ax1.plot(range(len(training_losses)), training_losses, 'b-',
             label='Training Loss')
    ax1.plot(range(len(validation_losses)), validation_losses, 'r-', 
             label='Validation Loss')
    
    # Add title and labels
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_ylim([-0.1, 1.1])

    # Add legend
    ax1.legend()
    
    # Show the plot
    plt.savefig(f'{dir_name}/training_curves.png')
    
    plt.close()

def plot_training_curves_grl(
    training_losses, training_state_losses, training_domain_losses, 
    validation_losses, validation_state_losses, validation_domain_losses,
    training_accs, validation_accs, dir_name):
       
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.plot(range(len(training_losses)), training_losses, 'b-',
             label='Total Training Loss')
    ax1.plot(range(len(training_state_losses)), training_state_losses, 'b--',
             label='State Training Loss')
    ax1.plot(range(len(training_domain_losses)), training_domain_losses, 'b:',
             label='Domain Training Loss')
    
    ax1.plot(range(len(validation_losses)), validation_losses, 'r-', 
             label='Total Validation Loss')
    ax1.plot(range(len(validation_state_losses)), validation_state_losses, 'r--', 
             label='State Validation Loss')
    ax1.plot(range(len(validation_domain_losses)), validation_domain_losses, 'r:', 
             label='Domain Validation Loss')
    
    # Add title and labels
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_ylim([-0.1, 5])

    # Add legend
    ax1.legend()

    ax2.plot(range(len(training_accs)), training_accs, 'b-',
             label='Training Accuracy')
    ax2.plot(range(len(validation_accs)), validation_accs, 'r-', 
             label='Validation Accuracy')
    
    # Add title and labels
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_ylim([-0.1, 1.1])

    # Add legend
    ax2.legend()

    # Show the plot
    plt.savefig(f'{dir_name}/training_curves.png')
    
    plt.close()

def calculate_metrics(outputs, labels, mask):
    true_positives = ((outputs == 1) & (labels == 1) & mask).sum().item()
    false_positives = ((outputs == 1) & (labels == 0) & mask).sum().item()
    true_negatives = ((outputs == 0) & (labels == 0) & mask).sum().item()
    false_negatives = ((outputs == 0) & (labels == 1) & mask).sum().item()
    
    counts = [true_positives, false_positives, true_negatives, false_negatives]
    
    tpr = true_positives / ((labels == 1) & mask).sum().item()
    fpr = false_positives / ((labels == 0) & mask).sum().item()
    tnr = true_negatives / ((labels == 0) & mask).sum().item()
    fnr = false_negatives / ((labels == 1) & mask).sum().item()
    
    rates = [tpr, fpr, tnr, fnr]
    
    accuracy = (true_positives + true_negatives) / mask.sum()
    
    return counts, rates, accuracy

def calculate_roc(labels, outputs, pad_mask, dir_name):
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(np.array(labels[pad_mask].flatten()), np.array(outputs[pad_mask].flatten()))

    # Compute AUC
    roc_auc = auc(fpr, tpr)

    # Compute best threshold
    youden_j = tpr - fpr
    best_threshold_index = np.argmax(youden_j)
    best_threshold = thresholds[best_threshold_index]
    best_tpr = tpr[best_threshold_index]
    best_fpr = fpr[best_threshold_index]

    # Plot the ROC curve
    plt.figure()
    plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC curve (area = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=2, linestyle="--")  # Diagonal line
    plt.scatter(best_fpr, best_tpr, color='red', label=f"Best Threshold ({best_threshold:.4f})", zorder=5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="best")
    plt.savefig(f'{dir_name}/roc_curve.png')
    plt.close()

    return best_threshold, best_tpr, best_fpr