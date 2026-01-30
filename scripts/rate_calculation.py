import sys, os
repo_start = '../scripts/'
sys.path.append(repo_start)

import pickle
import random
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.optimize import curve_fit, fsolve, least_squares
from scipy.linalg import logm

def count_events(seq_list, dt=0.02, min_frames=None):
    """
    Count states/transitions and also return fragment lengths for runs of 1s and 0s.
    Only counts events starting from index min_frames onward.
    If a sequence has fewer than min_frames elements, it is skipped.

    Returns:
      all_states: tuple (num_1s, num_0s)
      i_f_states: tuple (on_0, on_1, off_0, off_1)  # initial/final state counts
      transitions: tuple (count_0_0, count_0_1, count_1_0, count_1_1)
      active_fragments: list of floats (lengths of consecutive 1 runs * dt)
      inactive_fragments: list of floats (lengths of consecutive 0 runs * dt)
    """

    # Initialize counters
    on_0 = on_1 = off_0 = off_1 = 0
    num_1s = num_0s = 0
    count_0_0 = count_0_1 = count_1_0 = count_1_1 = 0
    active_fragments, inactive_fragments = [], []

    for seq in seq_list:           
        arr = np.atleast_1d(np.asarray(seq))
        s = arr.ravel().tolist()

        # Skip if too short
        if min_frames is not None and len(s) < min_frames:
            continue

        # Start analysis from min_frames onward
        if min_frames is not None:
            s = s[min_frames:]

        if len(s) == 0:
            continue

        # Count all states
        num_1s += s.count(1)
        num_0s += s.count(0)

        # Initial and final states
        if s[0] == 0:
            on_0 += 1
        elif s[0] == 1:
            on_1 += 1

        if s[-1] == 0:
            off_0 += 1
        elif s[-1] == 1:
            off_1 += 1

        # Count transitions
        for i in range(len(s) - 1):
            current, next_val = s[i], s[i + 1]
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

        # Run-length encoding for fragment lengths
        run_val = s[0]
        run_len = 1
        for x in s[1:]:
            if x == run_val:
                run_len += 1
            else:
                if run_val == 1:
                    active_fragments.append(run_len * dt)
                else:
                    inactive_fragments.append(run_len * dt)
                run_val = x
                run_len = 1
        # Append last run
        if run_val == 1:
            active_fragments.append(run_len * dt)
        else:
            inactive_fragments.append(run_len * dt)

    all_states = (num_1s, num_0s)
    i_f_states = (on_0, on_1, off_0, off_1)
    transitions = (count_0_0, count_0_1, count_1_0, count_1_1)
    return all_states, i_f_states, transitions, active_fragments, inactive_fragments

def prob_to_k(p, t):
    k = -np.log(1 - p) / t
    return k

def no_div_by_zero(numerator, denominator):
    if denominator == 0:
        return np.nan
    else:
        return numerator / denominator
    
def calc_probs_and_kinetics(all_states, i_f_states, transitions):
    num_1s, num_0s = all_states
    on_0, on_1, off_0, off_1 = i_f_states
    count_0_0, count_0_1, count_1_0, count_1_1 = transitions
    
    pa = no_div_by_zero(num_1s, (num_1s + num_0s))
    pi = no_div_by_zero(num_0s, (num_1s + num_0s))
    poni = no_div_by_zero(on_0, (on_0 + on_1))
    pona = no_div_by_zero(on_1, (on_0 + on_1))
    
    pact = no_div_by_zero(count_0_1, (count_0_1 + count_0_0 + off_0))   
    poi = no_div_by_zero(off_0, (count_0_1 + count_0_0 + off_0))
    pinact = no_div_by_zero(count_1_0, (count_1_0 + count_1_1 + off_1))
    poa = no_div_by_zero(off_1, (count_1_0 + count_1_1 + off_1))
    
    kact = prob_to_k(pact, 0.02)
    koi = prob_to_k(poi, 0.02)
    kinact = prob_to_k(pinact, 0.02)
    koa = prob_to_k(poa, 0.02)
    
    probs = (pa, pona, pi, poni)
    ks = (kact, kinact, koa, koi)
    
    return probs, ks

def plot_exponential_fits(active_fragments, inactive_fragments,
                          lambda_act, lambda_inact,
                          x_min=0.0, x_max_plot=0.5, bin_count=25,
                          figsize=(10,4), sharey=True, show=True):
    """
    Plot 1x2 grid of exponential fits for active and inactive fragments.
    - only plot histogram bars up to x_max_plot
    - handle empty data gracefully
    - do not shadow the `bin_count` argument
    Returns the figure and axes (fig, axes).
    """
    datasets = [("Active", np.asarray(active_fragments), lambda_act),
                ("Inactive", np.asarray(inactive_fragments), lambda_inact)]

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=sharey)

    for ax, (label, data, lam) in zip(axes, datasets):
        # keep only values inside plotting window and above x_min
        plot_data = data[(data >= x_min) & (data <= x_max_plot)]

        # histogram only of plot_data
        bin_edges = np.linspace(np.min(plot_data), x_max_plot, bin_count + 1)
        counts, bin_edges, patches = ax.hist(plot_data, bins=bin_edges, density=True,
                                             alpha=0.5, label='Data (<= {:.2f}s)'.format(x_max_plot))

        # x values for the pdf overlay (we only need to show it in plotting window)
        x = np.linspace(x_min, x_max_plot, 500)

        # truncated-exponential pdf (for X >= x_min)
        # f(x) = lambda * exp(-lambda * (x - x_min))  for x >= x_min,
        # and we must divide by survival(x_min)=1 (since left-truncation normalization handled by shift)
        # if you used a left-truncated MLE with shift, this is the correct overlay for x>=x_min.
        pdf = lam * np.exp(-lam * (x - x_min))
        # If you used a fit that assumed truncated values removed, the pdf above is correct for x>=x_min.

        ax.plot(x, pdf, 'r-', lw=2, label=f'Fit: λ={lam:.3f}\nMean={1/lam:.3f}')
        ax.set_xlim(0, x_max_plot)
        ax.set_xlabel("Fragment length (s)")
        ax.set_title(f"{label} fragments")
        ax.legend()

    axes[0].set_ylabel("Probability density")
    plt.tight_layout()

    if show:
        plt.show()

    return fig, axes

def fit_exponential_mle(fragments, min_frames=15):
    c = min_frames * 0.02
    x = np.asarray(fragments, dtype=float)
    x_filtered = x[x>=c]
    mean_obs = x_filtered.mean()

    # MLE for truncated (left-truncated at c) exponential: E[X|X>=c] = c + 1/lambda => lambda_hat = 1/(mean_obs - c)
    lam_hat = 1.0 / (mean_obs - c)

    return lam_hat

def fit_exponential_by_log_survival(fragments, min_frames=15, t_step=0.02, plot=False):
    x = np.asarray(fragments, dtype=float).ravel()

    # keep only observed >= c (left-truncated)
    c = min_frames * 0.02
    x = x[x >= c]
    n = x.size

    # Choose t grid for empirical survival
    x_max = x.max()
    if t_step is None:
        # if values are small integers or few unique values, use integer grid
        if np.all(np.isclose(x, np.round(x))):
            t_vals = np.arange(int(np.ceil(c)), int(np.floor(x_max)) + 1)
            if t_vals.size == 0:
                t_vals = np.array([c, x_max])
        else:
            t_vals = np.linspace(c, x_max, 80)
    else:
        t_vals = np.arange(c, x_max + t_step, t_step)

    # empirical survival S(t) = fraction of samples >= t, computed for t >= c
    S = np.array([(x >= t).sum() / n for t in t_vals])

    # only use points where S>0 for log
    valid = S > 0
    tt = t_vals[valid]
    logS = np.log(S[valid])

    # regress logS on (t - c) without intercept forced to 0? We'll keep intercept (should be -lambda * c)
    # Fit: logS = intercept + slope * (t - c); slope should be -lambda.
    A = np.vstack([tt - c, np.ones_like(tt)]).T
    slope, intercept = np.linalg.lstsq(A, logS, rcond=None)[0]

    # compute standard error of slope (OLS)
    y_pred = intercept + slope * (tt - c)
    residuals = logS - y_pred
    rss = np.sum(residuals**2)
    dof = max(1, tt.size - 2)
    sigma2 = rss / dof
    # variance of slope: sigma2 * (1 / sum((tt-c)^2))
    denom = np.sum((tt - c)**2)
    se_slope = np.sqrt(sigma2 / denom) if denom > 0 else np.nan

    lam_hat = -slope

    if plot:
        plt.figure(figsize=(5,4))
        plt.scatter(tt - c, logS, label="log S(t) (empirical)")
        xs = np.linspace(0, (tt - c).max(), 200)
        plt.plot(xs, intercept + slope * xs, 'r-', label=f"fit slope={slope:.4g}")
        plt.xlabel("t - c (s)")
        plt.ylabel("log S(t)")
        plt.title(f"log-survival fit (n={n}, λ={lam_hat:.3g})")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return lam_hat

def calc_probs_and_kinetics_new(all_states, i_f_states, transitions, 
                                active_fragments, inactive_fragments, min_frames=15,
                                plot=False, method='mle'):
    num_1s, num_0s = all_states
    on_0, on_1, off_0, off_1 = i_f_states
    count_0_0, count_0_1, count_1_0, count_1_1 = transitions
    
    pa = no_div_by_zero(num_1s, (num_1s + num_0s))
    pi = no_div_by_zero(num_0s, (num_1s + num_0s))
    
    poni = no_div_by_zero(on_0, (on_0 + on_1))
    pona = no_div_by_zero(on_1, (on_0 + on_1))

    if method == 'mle':
        lambda_act = fit_exponential_mle(active_fragments, min_frames)
        lambda_inact = fit_exponential_mle(inactive_fragments, min_frames)
    elif method == 'survival':
        lambda_act = fit_exponential_by_log_survival(active_fragments, min_frames)
        lambda_inact = fit_exponential_by_log_survival(inactive_fragments, min_frames)
    else:
        raise TypeError('Method specified must be "mle" or "survival"')
    
    if plot:
        plot_exponential_fits(active_fragments, inactive_fragments,
                            lambda_act, lambda_inact,
                            x_min=min_frames*0.02, figsize=(10,4), sharey=True, 
                            show=True)
        
    kinact = no_div_by_zero(count_1_0, (off_1 + count_1_0)) * lambda_act
    koa = no_div_by_zero(off_1, (off_1 + count_1_0)) * lambda_act    
    kact = no_div_by_zero(count_0_1, (off_0 + count_0_1)) * lambda_inact
    koi = no_div_by_zero(off_0, (off_0 + count_0_1)) * lambda_inact
    # print(count_0_1, off_0, (off_0 + count_0_1), lambda_inact)
        
    probs = (pa, pona, pi, poni)
    ks = (kact, kinact, koa, koi)
    
    return probs, ks
        
def kinetic_analysis_list(state_list, name, min_frames=15, plot=True, method='MLE'):
    
    all_states, i_f_states, transitions, active_fragments, inactive_fragments = count_events(state_list, 0.02, min_frames)

    probs, ks = calc_probs_and_kinetics_new(all_states, i_f_states, 
                                            transitions, 
                                            active_fragments, 
                                            inactive_fragments,
                                            min_frames=min_frames,
                                            plot=plot,
                                            method=method)

    # print(f'{name} ps: {" ".join(f"{x*100:.1f}" for x in probs)}, ks: {" ".join(f"{x:.2f}" for x in ks)}')
    
    return probs*100, ks

def two_exp(t, C1, lambda1, C2, lambda2):
    return C1 * np.exp(lambda1 * t) + C2 * np.exp(lambda2 * t)


def equations(vars, lambda_1, lambda_2, lambda_act, lambda_inact):
    ka, ki, kad, kid = vars
    
    # Calculate terms
    sum_all = ka + ki + kad + kid
    inner_term = ka*kad + kad*kid + ki*kid 
    
    discriminant = sum_all**2 - 4 * inner_term
    
    # Complex-safe sqrt
    sqrt_val = np.lib.scimath.sqrt(discriminant)
    
    # The 4 Equations (which should equal 0)
    eq1 = 0.5 * (-sum_all + sqrt_val) - lambda_1
    eq2 = 0.5 * (-sum_all - sqrt_val) - lambda_2
    eq3 = ki + kad - lambda_act   
    eq4 = ka + kid - lambda_inact
    
    # Return residuals
    return [np.real(eq1), np.real(eq2), eq3, eq4]

def solve_system(l1, l2, lact, linact):   
    # 1. Initial Guess
    # Important: Guess positive numbers so the solver starts in a valid region
    p0 = [1, 1, 1, 1]
    
    # 2. Constants to pass
    constants = (l1, l2, lact, linact)
    
    # 3. Solve with BOUNDS
    # bounds = ([lower_limits], [upper_limits])
    # We set 0 as lower limit, np.inf as upper limit
    res = least_squares(equations, p0, args=constants, bounds=(0, np.inf))
    
    # 4. Extract results
    ka, ki, kad, kid = res.x
        
    return ka, ki, kad, kid

def plot_rates(rates, k_val, sizes, title, save_path=None):
    num_sizes = rates.shape[0]      # 4
    num_params = rates.shape[2]     # 4

    fig, ax = plt.subplots(figsize=(10, 6))

    group_width = 0.8
    box_width = group_width / num_params

    positions = []
    data_for_plot = []

    for i in range(num_sizes):
        for k in range(num_params):
            data_for_plot.append(rates[i, :, k])
            positions.append(i + (k - num_params/2)*(box_width) + box_width/2)

    # --- Colors for each parameter ---
    colors = ["skyblue", "lightgreen", "salmon", "plum"]

    bp = ax.boxplot(
        data_for_plot,
        positions=positions,
        widths=box_width * 0.9,
        patch_artist=True,
    )

    # Apply colors
    for i, box in enumerate(bp['boxes']):
        box.set_facecolor(colors[i % num_params])
    
    # Plot k
    ax.axhline(y=k_val, linestyle="--", linewidth=2, color="black")

    # Axis formatting
    ax.set_xticks(range(num_sizes))
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Number of tracks")
    ax.set_ylabel("Rate Estimates")
    ax.set_title(title)

    # --- Legend (Key) ---
    labels = ["$k_a$", "$k_i$", "$k_{da}$", "$k_{di}$"]  # as you specified
    legend_handles = [Patch(facecolor=colors[i], label=labels[i]) for i in range(4)]
    ax.legend(handles=legend_handles, title="Rate Types", loc="upper right")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
        
def calc_probs(i_f_states, transitions):
    on_0, on_1, off_0, off_1 = i_f_states
    count_0_0, count_0_1, count_1_0, count_1_1 = transitions
        
    pact = no_div_by_zero(count_0_1, (count_0_1 + count_0_0 + off_0))   
    poi = no_div_by_zero(off_0, (count_0_1 + count_0_0 + off_0))
    pinact = no_div_by_zero(count_1_0, (count_1_0 + count_1_1 + off_1))
    poa = no_div_by_zero(off_1, (count_1_0 + count_1_1 + off_1))
            
    return pact, poi, pinact, poa
        
# if __name__ == "__main__": 
#     # Set parameters
#     sim_path = '/work/users/s/m/smyersn/elston/projects/gillespie/data/simulations/u_track/wound_healing/constant_k'
#     sim_list = [f for f in os.listdir(sim_path) if not f.endswith('_SUBSET.pkl')]
#     repeats = 10
#     sizes = [100, 1_000, 10_000, 100_000, 1_000_000]
#     min_frames = 1

#     for sim in sim_list:
#         with open(f'{sim_path}/{sim}', "rb") as f:
#             obj = pickle.load(f)
        
#         print(f'{sim} loaded!')
        
#         # Get k
#         match = re.search(r'k_([0-9]*\.?[0-9]+)', sim)
#         if match:
#             k_val = float(match.group(1))
                    
#         # Storage
#         rates = np.zeros((len(sizes), repeats, 4))
#         state_list = []
        
#         # Get tracks
#         for track in obj:
#             state_list.append(track[0])   
        
#         for i, size in enumerate(sizes):
#             for j in range(repeats):
#                 sampled_list = random.sample(state_list, size)
                
#                 # Get track lengths
#                 track_lengths = [len(sim)*0.02 for sim in sampled_list]
                
#                 # Build histogram for fitting
#                 hist_vals, bin_edges = np.histogram(track_lengths, bins=50, density=True)
#                 bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

#                 # Initial guesses
#                 p0 = [0.5, -2, 0.5, -2]

#                 # Fit using curve_fit
#                 params, _ = curve_fit(two_exp, bin_centers, hist_vals, p0=p0, bounds=([0,-np.inf,0,-np.inf],[50,0,50,0]))
#                 C1, lambda_1, C2, lambda_2 = params

#                 # Get lambdas from fragment histograms
#                 all_states, i_f_states, transitions, active_fragments, inactive_fragments = count_events(state_list, 0.02, min_frames)
#                 # lambda_act = fit_exponential_mle(active_fragments, min_frames=min_frames)
#                 # lambda_inact = fit_exponential_mle(inactive_fragments, min_frames=min_frames)

#                 lambda_act = fit_exponential_by_log_survival(active_fragments, min_frames=min_frames, t_step=0.02, plot=False)
#                 lambda_inact = fit_exponential_by_log_survival(inactive_fragments, min_frames=min_frames, t_step=0.02, plot=False)

#                 # Solve system of equations
#                 ka, ki, kad, kid = solve_system(lambda_1, lambda_2, lambda_act, lambda_inact)
                                
#                 rates[i, j, :] = ka, ki, kad, kid
                
#         plot_rates(rates, k_val, sizes, sim, f'{os.path.splitext(sim)[0]}.png')

if __name__ == "__main__": 
    # Set parameters
    sim_path = '/work/users/s/m/smyersn/elston/projects/gillespie/data/simulations/u_track/wound_healing/constant_k'
    sim_list = [f for f in os.listdir(sim_path) if not f.endswith('_SUBSET.pkl')]
    repeats = 10
    sizes = [100, 1_000, 10_000, 100_000]
    min_frames = 10

    for sim in sim_list:
        with open(f'{sim_path}/{sim}', "rb") as f:
            obj = pickle.load(f)
        
        print(f'{sim} loaded!')
        
        # Get k
        match = re.search(r'k_([0-9]*\.?[0-9]+)', sim)
        if match:
            k_val = float(match.group(1))
                    
        # Storage
        rates = np.zeros((len(sizes), repeats, 4))
        state_list = []
        
        # Get tracks
        for track in obj:
            state_list.append(track[0])   
        
        for i, size in enumerate(sizes):
            for j in range(repeats):
                sampled_list = random.sample(state_list, size)
                
                all_states, i_f_states, transitions, active_fragments, inactive_fragments = count_events(sampled_list, 0.02, 1)

                p_activate, p_dis_inact, p_inactivate, p_dis_act =  calc_probs(i_f_states, transitions)

                # 1. Define dt (Based on your count_events call, it seems to be 0.02)
                dt = 0.02 

                # 2. Construct Matrix P (3x3)
                # Row 0: Active, Row 1: Inactive, Row 2: Dissociated
                P = np.array([
                    [(1 - p_inactivate - p_dis_act), p_inactivate,                p_dis_act],
                    [p_activate,                     (1 - p_activate - p_dis_inact), p_dis_inact],
                    [0.0,                            0.0,                         1.0]
                ])

                # 3. Calculate Q via Matrix Logarithm
                # logm returns complex numbers; we take the real part as per the MATLAB code
                Q_logm = logm(P).real / dt

                # 4. Clean tiny numeric noise (thresholding)
                Q_logm[np.abs(Q_logm) < 1e-6] = 0

                # 5. Force rows to sum to zero (Re-normalize diagonal)
                # MATLAB: for i=1:3 ...
                for n in range(3):
                    # Sum of row excluding the diagonal element
                    off_diagonal_sum = np.sum(Q_logm[n, :]) - Q_logm[n, n]
                    Q_logm[n, n] = -off_diagonal_sum

                # 6. Extract Rates
                # Note: MATLAB is 1-based, Python is 0-based. 
                # (2,1) -> [1,0]
                ka  = Q_logm[1, 0] # k inactive to active
                kad = Q_logm[0, 2] # k active off
                ki  = Q_logm[0, 1] # k active to inactive
                kid = Q_logm[1, 2] # k inactive off
                                
                rates[i, j, :] = ka, ki, kad, kid
                
        plot_rates(rates, k_val, sizes, sim, f'{os.path.splitext(sim)[0]}.png')