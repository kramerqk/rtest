"""
Global configuration for paths and constants used throughout the project.
"""
from pathlib import Path
import json

# -- Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

# -- Physical constants
AU_TO_FS = 0.024188843265864  # https://en.wikipedia.org/wiki/Atomic_units
HA_TO_EV = 27.2114  # Hartree to eV conversion
SPEED_OF_LIGHT = 137.03599908410834  # Speed of light in atomic units
EV_UM = 1.239841984

# -- Configuration
MATPLOTLIB_NONINTERACTIVE_BACKEND = False

# -- Tmp directories for presentation
FOR_PRESENTATION_DIR = PROJECT_ROOT / "for_presentation"
FOR_PRESENTATION_IMAGES_DIR = FOR_PRESENTATION_DIR / "images"
FOR_PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
FOR_PRESENTATION_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# -- Directories
#       separated cubefiles and other output data due to cubefile space requirements
#       (matched through run_id's)
_OUT_DIR = PROJECT_ROOT / "out"  # Contains all output data
_CUBEFILES_DIR = _OUT_DIR / "cubefiles" # Contains cubefile outputs of runs

# -- Ensure directories exist
_OUT_DIR.mkdir(parents=True, exist_ok=True)
_CUBEFILES_DIR.mkdir(parents=True, exist_ok=True)

# -- Helper functions for path management
def get_cubefile_output_path(run_id: str) -> Path:
    """Get path to the cubefile output directory for a specific run."""
    cf_run_dir = _CUBEFILES_DIR / run_id
    cf_run_dir.mkdir(parents=True, exist_ok=True)
    return cf_run_dir

def get_data_path(run_id: str) -> Path:
    """Get path to the data directory for a specific run."""
    data_dir = _OUT_DIR / run_id / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
def get_figures_path(run_id: str) -> Path:
    """Get path to the figures directory for a specific run."""
    figures_dir = _OUT_DIR / run_id / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir

def write_js_config() -> None:
    """
    Generate JavaScript config file from Python globals.
    This ensures JavaScript visualization uses the same paths as Python.
    Called automatically at simulation start.
    """
    config = {
        "outDir": str(_OUT_DIR.relative_to(PROJECT_ROOT)),
        "cubefilesDir": str(_CUBEFILES_DIR.relative_to(PROJECT_ROOT))
    }
    
    config_path = PROJECT_ROOT / "web" / "config.js"
    with open(config_path, "w") as f:
        f.write("// Auto-generated from config/globals.py - DO NOT EDIT MANUALLY\n")
        f.write("// This file is regenerated on each simulation run\n")
        f.write(f"export const CONFIG = {json.dumps(config, indent=2)};\n")
