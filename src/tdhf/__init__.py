# currently just chatGPT-generated

"""
RTEST: Real Time Electronic Structure Theory

A Python package for real-time electronic structure theory simulations,
implementing Time-Dependent Hartree-Fock (TDHF) and Time-Dependent Density
Functional Theory (TDDFT) methods.
"""

__version__ = "0.0.1"
__author__ = "tbd"  # TODO

# Expose main simulation functions
from tdhf.methods.tdhf.td_hf import tdhf
from tdhf.methods.tddft.td_dft import td_dft_simulation

# Expose configuration
from tdhf.config.simulation_config import SimulationConfig

# Expose results
from tdhf.methods.shared.results import SimulationResults

# Expose calculables and pulses
from tdhf.methods.shared.calculable import Calculable
from tdhf.methods.shared.pulse import Pulse

# Expose logging utilities
from tdhf.logging.custom_logging import setup_logging

# Define what gets imported with "from tdhf import *"
__all__ = [
    "tdhf",
    "SimulationConfig",
    "SimulationResults",
    "Calculable",
    "Pulse",
    "setup_logging",
    "__version__",
]
