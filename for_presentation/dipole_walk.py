# load ./run0_induced_dipole_z.npy
# import progress bar lib
import sys
import tqdm
import os
import multiprocessing as mp
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for speed
import matplotlib.pyplot as plt
import numpy as np
from config.globals import PROJECT_ROOT, FOR_PRESENTATION_DIR, FOR_PRESENTATION_IMAGES_DIR, AU_TO_FS

# Add project root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

def time_to_fs(time_au: float) -> float:
    """Convert time from atomic units to femtoseconds."""
    return time_au * AU_TO_FS

def find_next_available_dirname(base_path: str, prefix: str) -> str:
    """Find the next available directory name with a given prefix."""
    index = 0
    while True:
        dir_name = f"{prefix}_{index}"
        full_path = os.path.join(base_path, dir_name)
        if not os.path.exists(full_path):
            return full_path
        index += 1

data = np.load(FOR_PRESENTATION_DIR / "run0_induced_dipole_x.npy")

# Pre-compute time conversion once
times_fs = time_to_fs(data[:, 0])

# create an image every 5 time steps and save in ./images/dipole_z_step_<step>.png
output_dir = find_next_available_dirname(str(FOR_PRESENTATION_IMAGES_DIR), "dipole_x")
os.makedirs(output_dir, exist_ok=True)

def create_plot(args):
    """Create a single plot - to be run in parallel."""
    i, step, times_fs, dipole_values, output_dir = args
    time = times_fs[step]
    dipole_value = dipole_values[step]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    # plot the dipole moment with a dot at the y value of current time
    ax.plot(times_fs, dipole_values, label='Induced Dipole Moment (x)', linewidth=1)
    ax.scatter([time], [dipole_value], color='red', s=50, zorder=5)  # mark current time
    ax.set_title(f"Induced Dipole Moment (x) at time {time:.2f} fs")
    ax.set_xlabel("Time [fs]")
    ax.set_ylabel("Induced Dipole Moment (a.u.)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, f"dipole_x_step_{i}.png"), dpi=650, bbox_inches='tight')
    plt.close(fig)

# Prepare arguments for parallel processing
steps = [(i, step, times_fs, data[:, 1], output_dir) 
         for i, step in enumerate(range(0, data.shape[0], 5))]

# Process in parallel using all available CPUs with chunking
with mp.Pool() as pool:
    list(tqdm.tqdm(pool.imap(create_plot, steps, chunksize=4), total=len(steps)))