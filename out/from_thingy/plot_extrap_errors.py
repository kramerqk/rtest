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

def create_lse_plot(args):
    """Create LSE error plot - to be run in parallel."""
    i, step, times_fs, rel_errors, output_dir = args
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Relative LSE (normalized by full signal range)
    ax.plot(times_fs, rel_errors, color='lightgray', linewidth=1, alpha=0.5, label='Full error data')
    ax.plot(times_fs[:step+1], rel_errors[:step+1], color='blue', linewidth=2, label='Error up to current time')
    ax.scatter([times_fs[step]], [rel_errors[step]], color='red', s=100, zorder=5, label='Current time')
    ax.set_title(f"Relative LSE at t={times_fs[step]:.2f} fs")
    ax.set_xlabel("Time [fs]")
    ax.set_ylabel("Relative LSE (normalized by full range)")
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Set consistent y-axis limits
    valid_rel = rel_errors[~np.isnan(rel_errors)]
    if len(valid_rel) > 0:
        y_min = max(0, np.min(valid_rel) - 0.1 * (np.max(valid_rel) - np.min(valid_rel)))
        y_max = np.max(valid_rel) + 0.1 * (np.max(valid_rel) - np.min(valid_rel))
        ax.set_ylim(y_min, y_max)
    
    fig.savefig(os.path.join(output_dir, f"error_step_{i:04d}.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

def create_pointwise_plot(args):
    """Create pointwise error plot - to be run in parallel."""
    i, step, times_fs, pointwise_errors, output_dir = args
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Pointwise relative error
    ax.plot(times_fs, pointwise_errors, color='lightgray', linewidth=1, alpha=0.5, label='Full error data')
    ax.plot(times_fs[:step+1], pointwise_errors[:step+1], color='green', linewidth=2, label='Error up to current time')
    ax.scatter([times_fs[step]], [pointwise_errors[step]], color='red', s=100, zorder=5, label='Current time')
    ax.set_title(f"Pointwise Relative Error at t={times_fs[step]:.2f} fs")
    ax.set_xlabel("Time [fs]")
    ax.set_ylabel("Mean Pointwise Relative Error")
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Set consistent y-axis limits
    valid_pointwise = pointwise_errors[~np.isnan(pointwise_errors)]
    if len(valid_pointwise) > 0:
        y_min = max(0, np.min(valid_pointwise) - 0.1 * (np.max(valid_pointwise) - np.min(valid_pointwise)))
        y_max = np.max(valid_pointwise) + 0.1 * (np.max(valid_pointwise) - np.min(valid_pointwise))
        ax.set_ylim(y_min, y_max)
    
    fig.savefig(os.path.join(output_dir, f"error_step_{i:04d}.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

# Get input directory from user or use default
import sys
if len(sys.argv) > 1:
    input_dir = sys.argv[1]
else:
    # Default to most recent dipole_x_extrap folder
    base_path = "out/images"
    extrap_folders = [d for d in os.listdir(base_path) if d.startswith("dipole_x_extrap_")]
    if not extrap_folders:
        print("No dipole_x_extrap folders found in out/images/")
        sys.exit(1)
    # Sort by the number suffix to get most recent
    extrap_folders.sort(key=lambda x: int(x.split('_')[-1]))
    input_dir = os.path.join(base_path, extrap_folders[-1])
    print(f"Using most recent folder: {input_dir}")

# Load error data
error_file = os.path.join(input_dir, "extrapolation_errors.npy")
if not os.path.exists(error_file):
    print(f"Error file not found: {error_file}")
    sys.exit(1)

errors = np.load(error_file)
print(f"Loaded {len(errors)} error values")

# Check if errors are 2D (new format with both metrics) or 1D (old format)
if errors.ndim == 2:
    rel_errors = errors[:, 0]
    pointwise_errors = errors[:, 1]
else:
    # Old format - only has relative LSE
    rel_errors = errors
    pointwise_errors = np.full_like(errors, np.nan)

# Load the original dipole data to get timestamps
data = np.load("out/from_thingy/run0_induced_dipole_x.npy")
times_au = data[:, 0]

# Get times corresponding to the error data (every 5 steps)
error_times_au = times_au[::5][:len(rel_errors)]  # Align with error array length
times_fs = time_to_fs(error_times_au)

# Create output subdirectories
lse_output_dir = find_next_available_dirname(input_dir, "extrap_errors_lse")
os.makedirs(lse_output_dir, exist_ok=True)

pointwise_output_dir = find_next_available_dirname(input_dir, "extrap_errors_pointwise_rel")
os.makedirs(pointwise_output_dir, exist_ok=True)

# Prepare arguments for parallel processing
lse_steps = [(i, i, times_fs, rel_errors, lse_output_dir) for i in range(len(rel_errors))]
pointwise_steps = [(i, i, times_fs, pointwise_errors, pointwise_output_dir) for i in range(len(rel_errors))]

# Process LSE plots in parallel
print(f"Generating {len(lse_steps)} LSE error plots...")
with mp.Pool() as pool:
    list(tqdm.tqdm(pool.imap(create_lse_plot, lse_steps, chunksize=4), total=len(lse_steps)))

# Process pointwise plots in parallel
print(f"Generating {len(pointwise_steps)} pointwise error plots...")
with mp.Pool() as pool:
    list(tqdm.tqdm(pool.imap(create_pointwise_plot, pointwise_steps, chunksize=4), total=len(pointwise_steps)))

print(f"\nLSE error plots saved to: {lse_output_dir}")
print(f"Pointwise error plots saved to: {pointwise_output_dir}")
