# currently just chatGPT-generated

"""
RTEST: Real Time Electronic Structure Theory

A Python package for real-time electronic structure theory simulations,
implementing Time-Dependent Hartree-Fock (TDHF) and Time-Dependent Density
Functional Theory (TDDFT) methods.
"""

__version__ = "0.0.1"
__author__ = "tbd"  # Update this

# Expose main simulation functions for convenient import
from tdhf.methods.tdhf.td_hf import tdhf
from tdhf.methods.tddft.td_dft import td_dft_simulation
from tdhf.config.input_config import InputConfig

# Define what gets imported with "from tdhf import *"
__all__ = [
    "tdhf",
    "td_dft_simulation", 
    "InputConfig",
    "__version__",
]
