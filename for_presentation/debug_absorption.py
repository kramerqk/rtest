import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from config.globals import PROJECT_ROOT, FOR_PRESENTATION_DIR, HA_TO_EV, SPEED_OF_LIGHT

# Add project root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

# Load dipole data for all three components
print("Loading dipole data...")
dipole_data_x = np.load(FOR_PRESENTATION_DIR / "run0_induced_dipole_x.npy")
dipole_data_y = np.load(FOR_PRESENTATION_DIR / "run0_induced_dipole_y.npy")
dipole_data_z = np.load(FOR_PRESENTATION_DIR / "run0_induced_dipole_z.npy")

dipole_values_x = dipole_data_x[:, 1]
dipole_values_y = dipole_data_y[:, 1]
dipole_values_z = dipole_data_z[:, 1]

print(f"Loaded {len(dipole_values_x)} dipole values for each component")
print(f"Dipole X range: {np.min(dipole_values_x):.6e} to {np.max(dipole_values_x):.6e}")
print(f"Dipole Y range: {np.min(dipole_values_y):.6e} to {np.max(dipole_values_y):.6e}")
print(f"Dipole Z range: {np.min(dipole_values_z):.6e} to {np.max(dipole_values_z):.6e}")

# Load field data for all three components
print("\nLoading field data...")
field_data_x = np.load(FOR_PRESENTATION_DIR / "run0_field_x.npy")
field_data_y = np.load(FOR_PRESENTATION_DIR / "run0_field_y.npy")
field_data_z = np.load(FOR_PRESENTATION_DIR / "run0_field_z.npy")

field_values_x = field_data_x[:, 1]
field_values_y = field_data_y[:, 1]
field_values_z = field_data_z[:, 1]

print(f"Loaded {len(field_values_x)} field values for each component")
print(f"Field X range: {np.min(field_values_x):.6e} to {np.max(field_values_x):.6e}")
print(f"Field Y range: {np.min(field_values_y):.6e} to {np.max(field_values_y):.6e}")
print(f"Field Z range: {np.min(field_values_z):.6e} to {np.max(field_values_z):.6e}")

# Use dt = 0.01 a.u. (from simulation parameters)
dt = 0.01
print(f"\ndt = {dt:.6e} a.u.")

# Calculate absorption spectrum (following results_analysis.py)
print("\nCalculating absorption spectrum...")
nt = len(dipole_values_x)
print(f"nt = {nt}")

# FFT for all components
dipole_fft_x = fft(np.array(dipole_values_x))[1 : nt // 2]
dipole_fft_y = fft(np.array(dipole_values_y))[1 : nt // 2]
dipole_fft_z = fft(np.array(dipole_values_z))[1 : nt // 2]

field_fft_x = fft(np.array(field_values_x))[1 : nt // 2]
field_fft_y = fft(np.array(field_values_y))[1 : nt // 2]
field_fft_z = fft(np.array(field_values_z))[1 : nt // 2]

print(f"dipole_fft_x: len={len(dipole_fft_x)}, max(abs)={np.max(np.abs(dipole_fft_x)):.6e}")
print(f"dipole_fft_y: len={len(dipole_fft_y)}, max(abs)={np.max(np.abs(dipole_fft_y)):.6e}")
print(f"dipole_fft_z: len={len(dipole_fft_z)}, max(abs)={np.max(np.abs(dipole_fft_z)):.6e}")
print(f"field_fft_x: len={len(field_fft_x)}, max(abs)={np.max(np.abs(field_fft_x)):.6e}")
print(f"field_fft_y: len={len(field_fft_y)}, max(abs)={np.max(np.abs(field_fft_y)):.6e}")
print(f"field_fft_z: len={len(field_fft_z)}, max(abs)={np.max(np.abs(field_fft_z)):.6e}")

# Calculate polarizability for each component (alpha_ii)
alpha_xx = dipole_fft_x / field_fft_x
alpha_yy = dipole_fft_y / field_fft_y
alpha_zz = dipole_fft_z / field_fft_z

# Average over all three components (trace/3)
# Match results_analysis.py logic exactly
alpha_trace_list = []
field_x_exists = np.max(np.abs(field_values_x)) > 1e-15
field_y_exists = np.max(np.abs(field_values_y)) > 1e-15
field_z_exists = np.max(np.abs(field_values_z)) > 1e-15

if field_x_exists:
    print("Including X component in polarizability trace.")
    alpha_trace_list.append(alpha_xx)
if field_y_exists:
    print("Including Y component in polarizability trace.")
    alpha_trace_list.append(alpha_yy)
if field_z_exists:
    print("Including Z component in polarizability trace.")
    alpha_trace_list.append(alpha_zz)

# If no fields exist, set to zero; otherwise sum and divide by 3 (not by len!)
if len(alpha_trace_list) == 0:
    alpha_trace = np.zeros_like(dipole_fft_x)
else:
    alpha_trace = sum(alpha_trace_list) / 3.0  # Always divide by 3, not by number of components!

print(f"alpha_trace: max(abs)={np.max(np.abs(alpha_trace)):.6e}, max(imag)={np.max(np.imag(alpha_trace)):.6e}")

# Frequency
w = fftfreq(n=nt)[1 : nt // 2] * (2 * np.pi / dt)
w_ev = w * HA_TO_EV

print(f"w: min={np.min(w):.6e}, max={np.max(w):.6e} a.u.")
print(f"w in eV: min={np.min(w_ev):.6e}, max={np.max(w_ev):.6e}")

# Absorption spectrum using the trace of polarizability
spectrum = (4.0 * w * np.pi / SPEED_OF_LIGHT) * np.imag(alpha_trace)

print(f"\nAbsorption spectrum:")
print(f"  min={np.min(spectrum):.6e}")
print(f"  max={np.max(spectrum):.6e}")
print(f"  mean={np.mean(spectrum):.6e}")

# Find peaks
positive_spectrum = np.where(spectrum > 0, spectrum, 0)
if np.max(positive_spectrum) > 0:
    peak_idx = np.argmax(positive_spectrum)
    print(f"  peak value: {positive_spectrum[peak_idx]:.6e} at w={w[peak_idx]:.6e} a.u. ({w[peak_idx]*HA_TO_EV:.6e} eV)")

# Plot
print("\nCreating plot...")
fig = plt.figure(figsize=(16, 14))

# Create time array for dipole plots
times_au = np.arange(len(dipole_values_x)) * dt

# Plot dipoles in time domain
ax1 = plt.subplot(4, 2, 1)
ax1.plot(times_au, dipole_values_x, linewidth=1, color='red', label='X')
ax1.set_title("Induced Dipole X vs Time")
ax1.set_xlabel("Time [a.u.]")
ax1.set_ylabel("Dipole [a.u.]")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2 = plt.subplot(4, 2, 2)
ax2.plot(times_au, dipole_values_y, linewidth=1, color='green', label='Y')
ax2.set_title("Induced Dipole Y vs Time")
ax2.set_xlabel("Time [a.u.]")
ax2.set_ylabel("Dipole [a.u.]")
ax2.grid(True, alpha=0.3)
ax2.legend()

ax3 = plt.subplot(4, 2, 3)
ax3.plot(times_au, dipole_values_z, linewidth=1, color='blue', label='Z')
ax3.set_title("Induced Dipole Z vs Time")
ax3.set_xlabel("Time [a.u.]")
ax3.set_ylabel("Dipole [a.u.]")
ax3.grid(True, alpha=0.3)
ax3.legend()

# Plot laser field FFT magnitude - zoomed to low freq where pulse energy is
ax4 = plt.subplot(4, 2, 4)
ax4.plot(w, np.abs(field_fft_x), linewidth=1, color='red', alpha=0.7, label='X')
ax4.plot(w, np.abs(field_fft_y), linewidth=1, color='green', alpha=0.7, label='Y')
ax4.plot(w, np.abs(field_fft_z), linewidth=1, color='blue', alpha=0.7, label='Z')
ax4.set_title("Laser Field FFT (Magnitude) - Low Freq")
ax4.set_xlabel("Frequency [a.u.]")
ax4.set_ylabel("|Field FFT|")
ax4.set_xlim(0, 0.1)  # Zoom to low frequencies where pulse energy is
ax4.grid(True, alpha=0.3)
ax4.legend()

# Plot laser field FFT magnitude in eV - full range
ax5 = plt.subplot(4, 2, 5)
ax5.plot(w_ev, np.abs(field_fft_x), linewidth=1, color='red', alpha=0.7, label='X')
ax5.plot(w_ev, np.abs(field_fft_y), linewidth=1, color='green', alpha=0.7, label='Y')
ax5.plot(w_ev, np.abs(field_fft_z), linewidth=1, color='blue', alpha=0.7, label='Z')
ax5.set_title("Laser Field FFT (Magnitude) - Full Range")
ax5.set_xlabel("Energy [eV]")
ax5.set_ylabel("|Field FFT|")
# Don't set xlim to see full range automatically
ax5.grid(True, alpha=0.3)
ax5.legend()

# Plot absorption spectrum in a.u.
ax6 = plt.subplot(4, 2, 6)
ax6.plot(w, spectrum, linewidth=1.5, color='purple')
ax6.set_title("Absorption Spectrum")
ax6.set_xlabel("Frequency [a.u.]")
ax6.set_ylabel("Absorption Spectrum (a.u.)")
ax6.set_xlim(0, 0.6)
ax6.grid(True, alpha=0.3)

# Plot absorption spectrum in eV
ax7 = plt.subplot(4, 2, (7, 8))
ax7.plot(w_ev, spectrum, linewidth=1.5, color='purple')
ax7.set_title("Absorption Spectrum (eV)")
ax7.set_xlabel("Energy [eV]")
ax7.set_ylabel("Absorption Spectrum (a.u.)")
ax7.set_xlim(0, 15)
ax7.grid(True, alpha=0.3)

plt.tight_layout()
print("\nShowing plot (close window to exit)...")
plt.show()
