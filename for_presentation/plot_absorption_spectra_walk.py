import sys
import tqdm
import os
import multiprocessing as mp
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for speed
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft, fftfreq
from methods.shared.extrapolate import damped_cos_multimode_extrapolate_shared_gamma
from config.globals import PROJECT_ROOT, FOR_PRESENTATION_DIR, FOR_PRESENTATION_IMAGES_DIR, HA_TO_EV, SPEED_OF_LIGHT, AU_TO_FS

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

def calculate_absorption_spectrum(dipole_values: np.ndarray, field_values: np.ndarray, dt: float, debug=True):
    """
    Calculate absorption spectrum from dipole and field data.
    
    Returns:
        w_au: Angular frequency in atomic units
        w_ev: Frequency in eV
        spectrum: Absorption spectrum
    """
    nt = len(dipole_values)
    
    if debug:
        print(f"  nt = {nt}")
        print(f"  dipole_values: min={np.min(dipole_values):.6e}, max={np.max(dipole_values):.6e}")
        print(f"  field_values: min={np.min(field_values):.6e}, max={np.max(field_values):.6e}")
    
    # FFT of dipole and field
    dipole_fft = fft(dipole_values)[1 : nt // 2]
    field_fft = fft(field_values)[1 : nt // 2]
    
    if debug:
        print(f"  dipole_fft: len={len(dipole_fft)}, max(abs)={np.max(np.abs(dipole_fft)):.6e}")
        print(f"  field_fft: len={len(field_fft)}, max(abs)={np.max(np.abs(field_fft)):.6e}")
    
    # Polarizability
    alpha = dipole_fft / field_fft
    
    if debug:
        print(f"  alpha: max(abs)={np.max(np.abs(alpha)):.6e}, max(imag)={np.max(np.imag(alpha)):.6e}")
    
    # Angular frequency
    w_au = fftfreq(n=nt)[1 : nt // 2] * (2 * np.pi / dt)
    w_ev = w_au * HA_TO_EV
    
    # Absorption spectrum
    spectrum = (4.0 * w_au * np.pi / SPEED_OF_LIGHT) * np.imag(alpha)
    
    if debug:
        print(f"  w_au: min={np.min(w_au):.6e}, max={np.max(w_au):.6e}")
        print(f"  spectrum: min={np.min(spectrum):.6e}, max={np.max(spectrum):.6e}")
    
    return w_au, w_ev, spectrum

def create_absorption_plot(args):
    """Create absorption spectrum plot with extrapolated data - to be run in parallel."""
    i, step, times_au, dipole_values, field_values, output_dir, dt, true_w_ev, true_spectrum = args
    
    # Data up to current time step
    times_up_to_step = times_au[:step+1]
    dipole_up_to_step = dipole_values[:step+1]
    
    # Perform extrapolation from current time (only if we have enough data points)
    if len(times_up_to_step) >= 10:
        try:
            ext_t, ext_mu = damped_cos_multimode_extrapolate_shared_gamma(
                times=times_up_to_step,
                values=dipole_up_to_step,
                dt=dt,
                steps_beyond=len(times_au) - step - 1,  # -1 because we already have step+1 points
                K=3,
                fix_gamma=True,
                gamma_bounds=(0.04, 0.04),
                use_global_gamma_guess=False,
            )
            
            # ext_mu contains: [original smoothed 0:step+1] + [extrapolated step+1:...]
            # We want exactly len(times_au) points
            combined_dipole = ext_mu[:len(times_au)]
            
        except Exception as e:
            # if step > 10, raise
            if step > 10:
                raise e
            # If extrapolation fails, just use actual data padded with zeros
            combined_dipole = np.concatenate([dipole_up_to_step, np.zeros(len(times_au) - step - 1)])
    else:
        # Not enough data points - use actual data padded with zeros
        combined_dipole = np.concatenate([dipole_up_to_step, np.zeros(len(times_au) - step - 1)])
    
    debug=True
    # Calculate absorption spectrum
    if debug:
        print(f"\nCalculating absorption spectrum for extrapolated data:")
    w_au, w_ev, spectrum = calculate_absorption_spectrum(combined_dipole, field_values, dt, debug=debug)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot true absorption spectrum (gray, in background)
    ax.plot(true_w_au, true_spectrum, linewidth=2, color='lightgray', alpha=0.7, label='True spectrum (full data)', zorder=1)
    
    # Plot extrapolated absorption spectrum
    ax.plot(w_au, spectrum, linewidth=2, color='blue', label='Extrapolated spectrum', zorder=2)
    ax.set_title(f"Absorption Spectrum (extrapolated from t={time_to_fs(times_au[step]):.2f} fs)")
    ax.set_xlabel("Frequency [a.u.]")
    ax.set_ylabel("Absorption Spectrum (a.u.)")
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Set reasonable axis limits
    ax.set_xlim(0, 0.6)  # in a.u. (roughly 0-16 eV)
    
    # Set y-axis limits based on the true spectrum to ensure visibility
    y_max = np.max(np.abs(true_spectrum)) * 1.2
    ax.set_ylim(-0.1 * y_max, y_max)
    
    if debug:
        print(f"\nPlot info:")
        print(f"  True spectrum range: [{np.min(true_spectrum):.6e}, {np.max(true_spectrum):.6e}]")
        print(f"  Extrap spectrum range: [{np.min(spectrum):.6e}, {np.max(spectrum):.6e}]")
        print(f"  Y-axis limits: [-{0.1*y_max:.6e}, {y_max:.6e}]")
    
    fig.savefig(os.path.join(output_dir, f"absorption_step_{i:04d}.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

# Get input directory from command line or use most recent
if len(sys.argv) > 1:
    input_dir = sys.argv[1]
else:
    # Default to most recent dipole_x_extrap folder
    base_path = str(FOR_PRESENTATION_IMAGES_DIR)
    extrap_folders = [d for d in os.listdir(base_path) if d.startswith("dipole_x_extrap_")]
    if not extrap_folders:
        print(f"No dipole_x_extrap folders found in {base_path}")
        sys.exit(1)
    # Sort by the number suffix to get most recent
    extrap_folders.sort(key=lambda x: int(x.split('_')[-1]))
    input_dir = os.path.join(base_path, extrap_folders[-1])
    print(f"Using most recent folder: {input_dir}")

# Load dipole and field data
print("Loading dipole and field data...")
dipole_data = np.load(FOR_PRESENTATION_DIR / "run0_induced_dipole_x.npy")
times_au = dipole_data[:, 0]
dipole_values = dipole_data[:, 1]

# Load field data
field_file = FOR_PRESENTATION_DIR / "run0_field_x.npy"
if not field_file.exists():
    print(f"Error: Field data file not found: {field_file}")
    print("Please specify the correct path to the field/pulse data.")
    sys.exit(1)

field_data = np.load(field_file)
field_values = field_data[:, 1]

# Verify data lengths match
if len(field_values) != len(dipole_values):
    print(f"Error: Field data length ({len(field_values)}) doesn't match dipole data length ({len(dipole_values)})")
    sys.exit(1)

# Get dt from data
dt = times_au[1] - times_au[0] if len(times_au) > 1 else 0.1

# Calculate true absorption spectrum (from full dipole data) once
print("Calculating true absorption spectrum...")
true_w_au, true_w_ev, true_spectrum = calculate_absorption_spectrum(dipole_values, field_values, dt)

# Create output directory
output_dir = find_next_available_dirname(input_dir, "absorption_spectra")
os.makedirs(output_dir, exist_ok=True)

# Prepare arguments for parallel processing (every 5 time steps)
steps = [(i, step, times_au, dipole_values, field_values, output_dir, dt, true_w_ev, true_spectrum) 
         for i, step in enumerate(range(0, len(times_au), 5))]

# Process in parallel using all available CPUs
print(f"Generating {len(steps)} absorption spectrum plots...")
with mp.Pool() as pool:
    list(tqdm.tqdm(pool.imap(create_absorption_plot, steps, chunksize=2), total=len(steps)))

print(f"\nAbsorption spectrum plots saved to: {output_dir}")
