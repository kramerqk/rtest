# read in absorption_spectrum.npy from 20260304_161006/data, 20260304_161121/data, 20260304_161130/data and 20260304_161140/data.

# from each also read in [folder_name]_input_config.yaml and read in the timeframe float.

# then plot all the spectra in one plot, make a legend with their timeframes and save it as absorption_spectra_comparison.png in ./for_presentation

import numpy as np
import matplotlib.pyplot as plt
import os
import yaml
import re

def load_absorption_spectrum(run_id):
    data_path = os.path.join("out", run_id, "data", f"{run_id}_absorption_spectrum.npy")
    if os.path.exists(data_path):
        return np.load(data_path)
    else:
        print(f"Warning: Absorption spectrum file not found for run_id {run_id} at path {data_path}")
        return None

def load_timeframe(run_id):
    yaml_path = os.path.join("out", run_id, "data", f"{run_id}_input_config.yaml")
    if os.path.exists(yaml_path):
        with open(yaml_path, "r") as f:
            content = f.read()
            # Use regex to find the timeframe value without parsing the whole file
            match = re.search(r"^\s*timeframe:\s*([0-9.]+)", content, re.MULTILINE)
            if match:
                return float(match.group(1))
            return None # Return None if timeframe is not found
    else:
        raise ValueError(f"Input config file not found for run_id {run_id} at path {yaml_path}")

def get_fwhm(energies, intensities):
    """
    Calculates the FWHM for a given spectrum segment using linear interpolation.
    """
    if len(intensities) < 2 or np.max(intensities) == 0:
        return None, None, None, None

    try:
        max_intensity_idx = np.argmax(intensities)
        max_intensity = intensities[max_intensity_idx]
        half_max = max_intensity / 2.0

        # Find indices of points on either side of the half-max crossing
        # Left side of the peak
        left_idx = np.where(intensities[:max_intensity_idx] < half_max)[0] # np.where returns tuple
        
        # if not left_idx.size: return None, None, None, None # Peak starts at the edge
        if not left_idx.size: raise ValueError("Peak starts at the edge, cannot calculate FWHM.")

        left_idx = left_idx[-1] # first to the left that is below half-max

        # Right side of the peak
        right_idx = np.where(intensities[max_intensity_idx:] < half_max)[0] # np.where returns tuple
        
        # if not right_idx.size: return None, None, None, None # Peak ends at the edge
        if not right_idx.size: raise ValueError("Peak ends at the edge, cannot calculate FWHM.")
        
        right_idx = right_idx[0] + max_intensity_idx # first to the right that is below half-max

        # Interpolate to find the exact energy at half-max
        l0 = left_idx
        l1 = left_idx + 1
        r0 = right_idx - 1
        r1 = right_idx
        fwhm_min = np.interp(half_max, [intensities[l0], intensities[l1]], [energies[l0], energies[l1]])
        # sort the points for interpolation
        fwhm_max = np.interp(half_max, [intensities[r1], intensities[r0]], [energies[r1], energies[r0]])
        # fwhm_min = np.interp(half_max, intensities[left_idx:left_idx+2], energies[left_idx:left_idx+2])
        # fwhm_max = np.interp(half_max, intensities[right_idx-1:right_idx+1], energies[right_idx-1:right_idx+1])
        
        fwhm = fwhm_max - fwhm_min
        
        return fwhm, half_max, fwhm_min, fwhm_max
    except (ValueError, IndexError):
        # This can happen if the peak is at the very edge of the data range
        return None, None, None, None


if __name__ == "__main__":
    run_ids = ["20260304_161006", "20260304_161121", "20260304_161130", "20260304_161140"]
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(run_ids)))

    for i, run_id in enumerate(run_ids):
        absorption_spectrum = load_absorption_spectrum(run_id)
        if absorption_spectrum is None:
            print(f"Skipping run_id {run_id} due to missing data.")
            continue
        timeframe = load_timeframe(run_id)
        
        # --- Isolate energy ranges for peak analysis ---
        range1_mask = (absorption_spectrum[:, 1] >= 5) & (absorption_spectrum[:, 1] <= 20)
        range2_mask = (absorption_spectrum[:, 1] >= 50) & (absorption_spectrum[:, 1] <= 65)
        
        spec_range1 = absorption_spectrum[range1_mask]
        spec_range2 = absorption_spectrum[range2_mask]

        # --- Calculate FWHM for both peaks ---
        fwhm1, half_max1, fwhm_min1, fwhm_max1 = get_fwhm(spec_range1[:, 1], spec_range1[:, 2])
        fwhm2, half_max2, fwhm_min2, fwhm_max2 = get_fwhm(spec_range2[:, 1], spec_range2[:, 2])

        # --- Build Legend Label ---
        legend_parts = [f"Timeframe: {timeframe} fs"]
        if fwhm1 is not None:
            legend_parts.append(f"FWHM1: {fwhm1:.2f} eV")
        if fwhm2 is not None:
            legend_parts.append(f"FWHM2: {fwhm2:.2f} eV")
        legend_label = " | ".join(legend_parts)

        # --- Plotting ---
        # Limit full spectrum to energies up to 65 eV for plotting
        plot_spectrum = absorption_spectrum[absorption_spectrum[:, 1] <= 65]
        line, = ax.plot(plot_spectrum[:, 1], plot_spectrum[:, 2], label=legend_label, color=colors[i])

        if fwhm1 is None or fwhm2 is None:
            raise ValueError(f"Could not calculate FWHM for run_id {run_id}. Check if peaks are properly defined and not at the edges of the spectrum.")

        # --- Shading and FWHM Lines ---
        if fwhm1 is not None:
            # ax.fill_between(spec_range1[:, 1], spec_range1[:, 2], where=(spec_range1[:, 2] > half_max1), color=line.get_color(), alpha=1)
            ax.hlines(y=half_max1, xmin=fwhm_min1, xmax=fwhm_max1, color=line.get_color(), linestyle='--', lw=1.5)
        
        if fwhm2 is not None:
            # ax.fill_between(spec_range2[:, 1], spec_range2[:, 2], where=(spec_range2[:, 2] > half_max2), color=line.get_color(), alpha=1)
            ax.hlines(y=half_max2, xmin=fwhm_min2, xmax=fwhm_max2, color=line.get_color(), linestyle='--', lw=1.5)

    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Relative Intensity")
    ax.set_title("Absorption Spectra Comparison (with FWHM)")
    ax.legend()
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    
    os.makedirs("for_presentation", exist_ok=True)
    plt.savefig(os.path.join("for_presentation", "absorption_spectra_comparison.png"), dpi=650)
    print("Plot saved to for_presentation/absorption_spectra_comparison.png")
    plt.show()