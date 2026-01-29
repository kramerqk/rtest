import sys
import numpy as np
from methods.shared.pulse import Pulse
from config.globals import PROJECT_ROOT, FOR_PRESENTATION_DIR

# Add project root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

# Load the dipole data to get the time points
print("Loading dipole data to get time points...")
dipole_data = np.load(FOR_PRESENTATION_DIR / "run0_induced_dipole_x.npy")
times_au = dipole_data[:, 0]

# Create pulse with the given configuration
print("Creating pulse with configuration:")
print("  intensity: 1e-5")
print("  center: 0.0")
print("  standard_deviation: 0.05")
print("  timing: 0.0")
print("  axis: [1,1,1] (using x-component)")

pulse = Pulse(
    intensity=1e-5,
    center=0.0,
    standard_dev=0.2,
    timing=0.0,
    axis="x"
)

# Calculate field values at each time point
print(f"Calculating field values for {len(times_au)} time points...")
field_values = np.array([pulse.get_laserpulse(t) for t in times_au])

# Combine times and field values into same format as dipole data
field_data = np.column_stack([times_au, field_values])

# Save to file
output_file = FOR_PRESENTATION_DIR / "run0_field_z.npy"
np.save(output_file, field_data)

print(f"\nField data saved to: {output_file}")
print(f"Shape: {field_data.shape}")
print(f"Max field value: {np.max(field_values):.6e}")
print(f"Min field value: {np.min(field_values):.6e}")
