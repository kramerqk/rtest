import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

import tqdm
import os
import multiprocessing as mp
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for speed
import matplotlib.pyplot as plt
import numpy as np
from methods.shared.extrapolate import damped_cos_multimode_extrapolate_shared_gamma

def time_to_fs(time_au: float) -> float:
    """Convert time from atomic units to femtoseconds."""
    au_to_fs = 0.02418884254  # 1 atomic unit of time in femtoseconds
    return time_au * au_to_fs

def find_next_available_dirname(base_path: str, prefix: str) -> str:
    """Find the next available directory name with a given prefix."""
    index = 0
    while True:
        dir_name = f"{prefix}_{index}"
        full_path = os.path.join(base_path, dir_name)
        if not os.path.exists(full_path):
            return full_path
        index += 1

def calculate_relative_lse(actual_values: np.ndarray, predicted_values: np.ndarray, full_data_range: float) -> float:
    """Calculate relative least squares error normalized by full signal range."""
    squared_errors = (actual_values - predicted_values) ** 2
    mean_squared_error = np.mean(squared_errors)
    if full_data_range == 0:
        return 0.0
    return np.sqrt(mean_squared_error) / full_data_range

def calculate_pointwise_relative_error(actual_values: np.ndarray, predicted_values: np.ndarray) -> float:
    """Calculate mean relative error where each point is normalized by its actual value."""
    # Add small epsilon to avoid division by zero
    epsilon = 1e-10
    abs_actual = np.abs(actual_values)
    
    # Only compute relative error for points where signal is significant
    # (above 1% of max signal to avoid noise amplification)
    threshold = 0.01 * np.max(abs_actual)
    valid_mask = abs_actual > threshold
    
    if np.sum(valid_mask) == 0:
        return 0.0
    
    # Point-wise relative errors: |actual - predicted| / |actual|
    relative_errors = np.abs(actual_values[valid_mask] - predicted_values[valid_mask]) / (abs_actual[valid_mask] + epsilon)
    
    return np.mean(relative_errors)

def create_plot_with_extrapolation(args):
    """Create a single plot with extrapolation - to be run in parallel."""
    i, step, times_au, dipole_values, output_dir, dt, full_data_range = args
    
    # Data up to current time step
    times_up_to_step = times_au[:step+1]
    dipole_up_to_step = dipole_values[:step+1]
    
    # Perform extrapolation from current time (only if we have enough data points)
    extrapolation_failed = False
    if len(times_up_to_step) >= 10:
        try:
            ext_t, ext_mu = damped_cos_multimode_extrapolate_shared_gamma(
                times=times_up_to_step,
                values=dipole_up_to_step,
                dt=dt,
                steps_beyond=len(times_au) - step,  # extrapolate to end of data
                K=3,
                fix_gamma=True,
                gamma_bounds=(0.04, 0.04),
                use_global_gamma_guess=False,
            )
            
            # Calculate error on the extrapolated part (comparing to actual future data)
            if step < len(times_au) - 1:
                # Future actual data
                future_indices = np.arange(step+1, len(times_au))
                actual_future = dipole_values[future_indices]
                
                # Extrapolated predictions for future times
                # ext_mu contains: [fitted data for 0:step+1] + [extrapolated data for step+1:end]
                # So the extrapolated part starts at index step+1
                predicted_future = ext_mu[step+1:]
                
                # Make sure arrays are same length
                min_len = min(len(actual_future), len(predicted_future))
                actual_future = actual_future[:min_len]
                predicted_future = predicted_future[:min_len]
                
                # Calculate both error metrics
                rel_error = calculate_relative_lse(actual_future, predicted_future, full_data_range)
                pointwise_error = calculate_pointwise_relative_error(actual_future, predicted_future)
            else:
                rel_error = 0.0
                pointwise_error = 0.0
                
        except Exception as e:
            # If extrapolation fails for any other reason, handle gracefully
            ext_t = times_au
            ext_mu = np.zeros_like(dipole_values)
            rel_error = np.nan
            pointwise_error = np.nan
            extrapolation_failed = True
    else:
        # Not enough data points for extrapolation
        ext_t = times_au
        ext_mu = np.zeros_like(dipole_values)
        rel_error = np.nan
        pointwise_error = np.nan
        extrapolation_failed = True
    
    # Convert times to fs for plotting
    times_fs = time_to_fs(times_au)
    time_current_fs = time_to_fs(times_au[step])
    ext_t_fs = time_to_fs(np.array(ext_t))
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot actual full data (light gray)
    ax.plot(times_fs, dipole_values, color='lightgray', linewidth=1, label='Actual (full)', alpha=0.5)
    
    # Plot data up to current time (solid blue)
    ax.plot(times_fs[:step+1], dipole_values[:step+1], color='blue', linewidth=2, label='Data up to current time')
    
    # Plot extrapolated part (dashed orange) only if extrapolation succeeded
    if not extrapolation_failed:
        ax.plot(ext_t_fs, ext_mu, color='orange', linewidth=2, linestyle='--', label='Extrapolated')
    
    # Mark current time with red dot
    ax.scatter([time_current_fs], [dipole_values[step]], color='red', s=100, zorder=5, label='Current time')
    
    error_text = f"{rel_error:.6f}" if not np.isnan(rel_error) else "N/A (insufficient data)"
    pointwise_text = f"{pointwise_error:.6f}" if not np.isnan(pointwise_error) else "N/A"
    ax.set_title(f"Induced Dipole Moment (x) at t={time_current_fs:.2f} fs\nRel. LSE: {error_text} | Pointwise: {pointwise_text}")
    ax.set_xlabel("Time [fs]")
    ax.set_ylabel("Induced Dipole Moment (a.u.)")
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    fig.savefig(os.path.join(output_dir, f"dipole_x_extrap_step_{i:04d}.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    return (rel_error, pointwise_error)

# Load data
data = np.load("out/from_thingy/run0_induced_dipole_x.npy")
times_au = data[:, 0]
dipole_values = data[:, 1]

# Calculate full data range for consistent error normalization
full_data_range = np.max(dipole_values) - np.min(dipole_values)

# Get dt from data
dt = times_au[1] - times_au[0] if len(times_au) > 1 else 0.1

# Create output directory
output_dir = find_next_available_dirname("out/images", "dipole_x_extrap")
os.makedirs(output_dir, exist_ok=True)

# Prepare arguments for parallel processing (every 5 time steps)
steps = [(i, step, times_au, dipole_values, output_dir, dt, full_data_range) 
         for i, step in enumerate(range(0, data.shape[0], 5))]

# debug
# steps = steps[:10]

# Process in parallel using all available CPUs
print(f"Generating {len(steps)} frames with extrapolation...")
with mp.Pool() as pool:
    errors = list(tqdm.tqdm(pool.imap(create_plot_with_extrapolation, steps, chunksize=2), total=len(steps)))

# Save errors to file
errors_array = np.array(errors)  # Now shape (n_frames, 2) with [rel_error, pointwise_error]
np.save(os.path.join(output_dir, "extrapolation_errors.npy"), errors_array)

print(f"\nFrames saved to: {output_dir}")
print(f"Errors saved to: {os.path.join(output_dir, 'extrapolation_errors.npy')}")
print(f"Mean relative LSE: {np.nanmean(errors_array[:, 0]):.6f}")
print(f"Max relative LSE: {np.nanmax(errors_array[:, 0]):.6f}")
print(f"Mean pointwise error: {np.nanmean(errors_array[:, 1]):.6f}")
print(f"Max pointwise error: {np.nanmax(errors_array[:, 1]):.6f}")
