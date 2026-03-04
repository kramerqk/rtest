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
from rtest.methods.tdhf.td_hf import tdhf

# Expose configuration
from rtest.config.simulation_config import SimulationConfig

# Expose results
from rtest.methods.shared.results import SimulationResults

# Expose calculables and pulses
from rtest.methods.shared.calculable import Calculable
from rtest.methods.shared.pulse import Pulse

# Expose logging utilities
from rtest.logging.custom_logging import setup_logging

# Define what gets imported with "from rtest import *"
__all__ = [
    "tdhf",
    "SimulationConfig",
    "SimulationResults",
    "Calculable",
    "Pulse",
    "setup_logging",
    "__version__",
]
