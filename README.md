<!-- Currently entirely Copilot-generated -->
# RTEST: Real Time Electronic Structure Theory

<img src="./favicon.ico" width="50">

## Code Check
![Ruff Code Check](https://github.com/kramerqk/tdhf_proto/actions/workflows/ruff.yml/badge.svg)

## Overview
RTEST is a Python package for real-time electronic structure theory simulations, implementing Time-Dependent Hartree-Fock (TDHF) and Time-Dependent Density Functional Theory (TDDFT) methods.

## Requirements
- **Linux or macOS** (PySCF is not supported on native Windows - use WSL on Windows)
- Python 3.10 or higher
- PySCF 2.11.0
- NumPy, SciPy, Matplotlib
- Additional dependencies listed in `pyproject.toml`

**Windows Users:** PySCF only runs on Linux/macOS. Windows users must use [WSL (Windows Subsystem for Linux)](https://learn.microsoft.com/en-us/windows/wsl/install) to run this software.

## Installation

### Recommended: Create a Virtual Environment First
It's recommended to use a virtual environment to avoid conflicts with other Python packages:

```bash
# Clone the repository
git clone https://github.com/kramerqk/TDHF_Proto.git
# Or with SSH: git clone git@github.com:kramerqk/TDHF_Proto.git
cd TDHF_Proto

# On Ubuntu/Debian (including WSL), install venv if not already available:
# sudo apt install python3-venv

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Linux/macOS/WSL
```

### Method 1: Install as Package (Recommended)
Install in editable mode with all dependencies (run from the project root):

```bash
pip install --prefer-binary -e .
```

**Note:** The `--prefer-binary` flag is recommended to install pre-compiled binaries for PySCF, which is much faster than building from source.

### Method 2: Using requirements.txt
Alternatively, install dependencies using requirements.txt:

```bash
pip install -r requirements.txt
```

## Quick Start

1. Copy the template configuration file:
```bash
cp input.template.yaml input.yaml
```

2. Edit `input.yaml` to configure your simulation (see comments in the file for options)

3. Run a simulation:
```bash
python main.py
```

4. **Output files** will be saved in `out/<run_id>/` where `<run_id>` is a timestamp-based identifier (e.g., `out/20260129_143052/`). Output may include (see `input.yaml`):
   - Simulation data (.npy)
   - Generated plots and figures
   - Cube files for visualization

5. **Visualize results** (if cubefile-generation was enabled in `input.yaml`):
```bash
python3 -m http.server
```
Then open http://localhost:8000 in your browser to view the 3D molecular visualization (automatically loads the latest run with cube files)

## Configuration
The simulation is configured via `input.yaml`. Key options include:
- **Simulation method**: Choose between Hartree-Fock (`hf`) or DFT (`dft`, `dft_not_von_neumann`)
- **System definition**: Define your molecular system
- **Propagation parameters**: Set timesteps, integration methods, etc.

See `input.template.yaml` for detailed configuration options and explanations.

## Project Structure
- `methods/` - Core simulation methods (TDHF, TDDFT, TDHFCIS)
- `modules/` - Integration schemes and propagators
- `config/` - Configuration handling and validation
- `analysis/` - Post-simulation analysis tools
- `plotting/` - Visualization utilities
- `cubefile/` - Cube file generation for molecular visualization

## References
[Lorensen1987] Lorensen, W. E., & Cline, H. E. (1987). Marching cubes: A high resolution 3D surface construction algorithm. ACM SIGGRAPH Computer Graphics, 21(4), 163–169. https://doi.org/10.1145/37402.37422 \
[Bourke1994] Polygonising a scalar field (Marching Cubes). (1994, May). https://paulbourke.net/geometry/polygonise/
