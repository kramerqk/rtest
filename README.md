<!-- Currently entirely Copilot-generated -->

<img src="web/favicon.ico" width="50">

# RTEST: Real Time Electronic Structure Theory

![Ruff Code Check](https://github.com/kramerqk/tdhf_proto/actions/workflows/ruff.yml/badge.svg)
![Pytest](https://github.com/kramerqk/tdhf_proto/actions/workflows/pytest.yml/badge.svg)

## Overview
RTEST is a Python package for real-time electronic structure theory simulations, implementing Time-Dependent Hartree-Fock (TDHF) and Time-Dependent Density Functional Theory (TDDFT) methods.

Import and use RTEST in your Python scripts for programmatic control over simulations. Alternatively, you can also use RTEST as a CLI tool with YAML configuration files (see [CLI Usage](#alternative-using-as-a-cli-tool) below).

## Requirements
- **Linux or macOS** (PySCF is not supported on native Windows - use WSL on Windows)
- Python 3.10 or higher
- PySCF 2.11.0
- NumPy, SciPy, Matplotlib
- Additional dependencies listed in `pyproject.toml`

**Windows Users:** PySCF only runs on Linux/macOS. Windows users must use [WSL (Windows Subsystem for Linux)](https://learn.microsoft.com/en-us/windows/wsl/install) to run this software.

## Installation

Install directly from GitHub:
```bash
# Create and activate virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Linux/macOS/WSL

# install
pip install --prefer-binary git+https://github.com/kramerqk/TDHF_Proto.git
```

**Note:** The `--prefer-binary` flag is recommended for PySCF, which is a dependency of the project.

### Updating

To update to the latest version:
```bash
pip install --upgrade --force-reinstall --no-deps git+https://github.com/kramerqk/TDHF_Proto.git
```

To check your current version:
```bash
pip show rtest
```

## Usage

### Quick Start

```python
from typing import List
from rtest import tdhf, SimulationConfig, SimulationResults, setup_logging

# Enable logging
setup_logging("INFO")

# Create a configuration using .create() (calculables, pulses, etc. set automatically)
config = SimulationConfig.create(
    molecule="H 0 0 0; H 0 0 0.74",  # H2 molecule
    basis="sto-3g",
    dt=0.01,
    timeframe=150.0
)

# Disable cubefile saving
config.save = False 

# Run the simulation
results: List[SimulationResults] = tdhf(config, method="tdhf")

# Access the results
print(f"Simulation results: {results}")

# Access specific data from the results via the DataHandler
induced_dipole_x = results[0].data_handler.get_data('induced_dipole_x')
print(f"induced_dipole_x data: {induced_dipole_x}")
```

### Advanced Configuration

```python
from rtest import tdhf, SimulationConfig
from rtest.methods.shared.pulse import Pulse
from rtest.methods.shared.calculable import Calculable

# Custom configuration with pulses and observables
config = SimulationConfig(
    molecule="H2O",
    basis="6-31g**",
    dt=0.01,
    timeframe=150.0,
    # define specific laser pulses yourself
    pulses=[
        Pulse.GAUSSIAN_DEFAULTS(axis="x")[0],
        Pulse.GAUSSIAN_DEFAULTS(axis="y")[0],
    ],
    # define what to calculate for returned results
    calculables=[
        Calculable.INDUCED_DIPOLE_DEFAULT(axis="x"),
        Calculable.INDUCED_DIPOLE_DEFAULT(axis="y"),
    ],
    # calculate an approximated absorption spectrum 
    # (off-diagonal of polarizability-tensor assumed = 0)
    approximate_absorption_spectrum=True,
    # save density-diff to ground state as .cube-file every 25 steps
    save=True,
    frames_interval=25
)

results = tdhf(config)

# Access the results
print(results[0].data_handler.get_data("induced_dipole_x"))
print(results[0].data_handler.get_data("induced_dipole_y"))
```

### Enabling Logging

You easily enable logging by calling `setup_logging`:

<!-- **Option 1: Use the built-in helper (recommended for quick setup)** -->
```python
from rtest import setup_logging

# Enable logging
setup_logging("INFO")

# Now run the simulation
from rtest import tdhf, SimulationConfig
...
```

<!-- **Option 2: Configure logging yourself (for advanced users)**
```python
import logging

# Basic configuration
logging.basicConfig(level=logging.INFO)

# Or configure just the tdhf logger
logging.getLogger("tdhf").setLevel(logging.INFO)
logging.getLogger("tdhf").addHandler(logging.StreamHandler())
``` -->

**Available log levels:**
- `"WARNING"` - Only show warnings and errors
- `"INFO"` - Show progress and important events (recommended)
- `"VERBOSE"` - Show more detailed information
- `"DEBUG"` - Show all debugging information

## Project Structure
- `src/rtest/analysis/` - Post-simulation analysis
- `src/rtest/config/` - Globals, config-handling of both CLI [`.yaml`] and library-usage
- `src/rtest/cubefile/` - Cube file generation for molecular visualization
- `src/rtest/definitions` - Molecule coordinate definitions (`"H2"`, `"H2O"`, etc.)
- `src/rtest/helpers` - Misc. helpers
- `src/rtest/logging` - Logging utility
- `src/rtest/methods/` - Core simulation methods (TDHF [hf, dft], ~~TDDFT~~, ~~TDHFCIS~~)
- `src/rtest/modules/` - Propagators, misc.
- `src/rtest/plotting/` - Visualization utilities
- `src/rtest/results` - Results plotting and saving

---

## Alternative: Using as a CLI Tool

If you prefer to run simulations via YAML configuration files rather than programmatically, RTEST can also be used as a CLI tool.

### Installation for CLI Usage

Clone the repository and install in editable mode:

```bash
# Clone the repository
git clone https://github.com/kramerqk/TDHF_Proto.git
# Or with SSH: git clone git@github.com:kramerqk/TDHF_Proto.git
cd TDHF_Proto

# On Ubuntu/Debian (including WSL), install venv if not already available:
# sudo apt install python3-venv

# Create and activate virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Linux/macOS/WSL

# Install in editable mode
pip install --prefer-binary -e .
```

Alternatively, install dependencies using requirements.txt:
```bash
pip install -r requirements.txt
```

On WSL, you may need `pip install PyQt6` for matplotlib to display the generated plots in an interactive window. The corresponding .png-file will be saved regardless.

### CLI Usage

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

### CLI Configuration

The CLI simulation is configured via `input.yaml`. Key options include:
- **Simulation method**: Hartree-Fock (`hf`) or density functional theory (`dft`)
- **System definition**: Define your molecular system
- **Propagation parameters**: Set timesteps, integration methods, etc.

See `input.template.yaml` for detailed configuration options and explanations.

---

## References
[Lorensen1987] Lorensen, W. E., & Cline, H. E. (1987). Marching cubes: A high resolution 3D surface construction algorithm. ACM SIGGRAPH Computer Graphics, 21(4), 163–169. https://doi.org/10.1145/37402.37422 \
[Bourke1994] Polygonising a scalar field (Marching Cubes). (1994, May). https://paulbourke.net/geometry/polygonise/
