# load run0_field_x and plot it

import sys
import numpy as np
import matplotlib.pyplot as plt
from config.globals import PROJECT_ROOT, FOR_PRESENTATION_DIR

# Add project root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

data = np.load(FOR_PRESENTATION_DIR / "run0_field_z.npy")

# plot the fft of the field

import scipy.fft as fft

times = data[:, 0]
field_values = data[:, 1]
fft_values = fft.fft(field_values)
freqs = fft.fftfreq(len(times), d=(times[1] - times[0]))
plt.figure(figsize=(10, 6))
nt = len(field_values)
freqs = freqs[1 : nt // 2]
fft_values = fft_values[1 : nt // 2]
plt.plot(freqs, fft_values)
plt.show()