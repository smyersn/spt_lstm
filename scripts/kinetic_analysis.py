import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

def count_events(sequence):
    sequence_list = sequence.squeeze().tolist()
    count_0_0, count_0_1, count_1_0, count_1_1 = 0, 0, 0, 0
    count_0, count_1 = 0, 0

    for i in range(len(sequence_list) - 1):
        current = sequence_list[i]
        next_val = sequence_list[i + 1]
        
        # Count number of active and inactive particles  
        if current == 0:
            count_0 += 1
            
        elif current == 1:
            count_1 += 1
        
        # Count transitions
        if current == 0:
            if next_val == 0:
                count_0_0 += 1
            else:
                count_0_1 += 1
        else:
            if next_val == 0:
                count_1_0 += 1
            else:
                count_1_1 += 1
    
    # Get initial and final states
    state_i = sequence_list[0]
    state_f = sequence_list[-1]

    # Include final state in counting
    if state_f == 0:
        count_0 += 1
    
    elif state_f == 1:
        count_1 += 1

    # Package data
    state_counts = (count_0, count_1)
    trans_counts = (count_0_0, count_0_1, count_1_0, count_1_1)
    
    return state_i, state_f, state_counts, trans_counts


def prob_to_rate(p, t):
    return (-np.log(1 - p)) / t

def calculate_kinetics(state_counts, trans_counts, state_f_0, state_f_1):
    count_0, count_1 = state_counts
    count_0_0, count_0_1, count_1_0, count_1_1 = trans_counts
    p_active = count_0_1 / (count_0_0 + count_0_1)
    p_inactive = count_1_0 / (count_1_0 + count_1_1)
    
    ka = prob_to_rate(p_active, count_1*0.02)
    ki = prob_to_rate(p_inactive, count_0*0.02)
    
    p_active_off = state_f_1 / count_1
    p_inactive_off = state_f_0 / count_0

    koa = prob_to_rate(p_active_off, count_1*0.02)
    koi = prob_to_rate(p_inactive_off, count_0*0.02)
    
    return ka, ki, koa, koi