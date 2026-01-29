"""
Global configuration for paths and constants used throughout the project.
"""
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Physical constants
AU_TO_FS = 0.024188843265864  # https://en.wikipedia.org/wiki/Atomic_units
HA_TO_EV = 27.2114  # Hartree to eV conversion
SPEED_OF_LIGHT = 137.03599908410834  # Speed of light in atomic units

# Data directories
FOR_PRESENTATION_DIR = PROJECT_ROOT / "for_presentation"
OUTPUT_DIR = PROJECT_ROOT / "output"
IMAGES_DIR = OUTPUT_DIR / "images"
RESULTS_DIR = PROJECT_ROOT / "results"

# Ensure output directories exist
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Helper functions for path management
def get_output_path(run_id: str, filename: str = None) -> Path:
    """
    Get path to an output file or directory for a specific run.
    
    Args:
        run_id: The run identifier
        filename: Optional filename. If None, returns the run directory.
    
    Returns:
        Path to the output file or directory
    """
    run_dir = OUTPUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if filename:
        return run_dir / filename
    return run_dir

def get_results_path(run_id: str) -> Path:
    """Get path to the results directory for a specific run."""
    results_dir = OUTPUT_DIR / run_id / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir

def get_figures_path(run_id: str) -> Path:
    """Get path to the figures directory for a specific run."""
    figures_dir = OUTPUT_DIR / run_id / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir