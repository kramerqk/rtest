#!/usr/bin/env python3
import numpy as np
import json
import os
import matplotlib.pyplot as plt
# Automatically find the folder where the script lives
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BIN_PATH = os.path.join(SCRIPT_DIR, "density_initial.bin")
META_PATH = os.path.join(SCRIPT_DIR, "density_initial_meta.json")
def check_density_bin(bin_path=BIN_PATH, meta_path=META_PATH):
    """Verify that the density binary file matches its metadata and visualize basic slices."""
    print(f"Looking for files in: {os.path.dirname(bin_path)}")
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"Binary file not found: {bin_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata JSON not found: {meta_path}")

    # --- Load metadata ---
    with open(meta_path, "r") as f:
        meta = json.load(f)

    nx, ny, nz = meta["nx"], meta["ny"], meta["nz"]
    dtype = meta.get("dtype", "float32")

    print(f"Metadata loaded:")
    print(f"  Dimensions: ({nx}, {ny}, {nz})")
    print(f"  Data type:  {dtype}")
    print(f"  Expected size: {nx*ny*nz*np.dtype(dtype).itemsize/1e6:.2f} MB")

    # --- Read the binary file ---
    rho_flat = np.fromfile(bin_path, dtype=dtype)
    if rho_flat.size != nx * ny * nz:
        raise ValueError(f"Size mismatch! Got {rho_flat.size}, expected {nx*ny*nz}")

    rho = rho_flat.reshape((nx, ny, nz))

    print(f"\nLoaded density volume successfully.")
    print(f"  min(rho) = {rho.min():.3e}")
    print(f"  max(rho) = {rho.max():.3e}")
    print(f"  mean(rho) = {rho.mean():.3e}")
    print(f"  total integral ≈ {rho.sum():.3e}")

    # --- Quick visualization ---
    midx, midy, midz = nx // 2, ny // 2, nz // 2
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].imshow(rho[midx, :, :].T, origin="lower", cmap="viridis")
    axs[0].set_title(f"X slice @ {midx}")
    axs[1].imshow(rho[:, midy, :].T, origin="lower", cmap="viridis")
    axs[1].set_title(f"Y slice @ {midy}")
    axs[2].imshow(rho[:, :, midz].T, origin="lower", cmap="viridis")
    axs[2].set_title(f"Z slice @ {midz}")
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()

    return rho


if __name__ == "__main__":
    rho = check_density_bin()
