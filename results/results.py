from typing import List
import numpy as np
from config.input_config import InputConfig
from methods.shared.results import AnalysisResults, SimulationResults


def save_results(analysis_results: AnalysisResults, sim_results: List[SimulationResults], ic: InputConfig) -> None:
    """
    Save the analysis results to disk.

    Parameters:
    - analysis_results: The results obtained from further_analysis.
    - sim_results: List of SimulationResults objects containing simulation data.
    - ic: InputConfig object containing configuration details.
    """
    import os
    import pickle
    import logging

    logger = logging.getLogger("RESULTS_SAVER")
    output_dir = "out/"
    os.makedirs(output_dir, exist_ok=True)

    # save numpy arrays
    
    for a in ["x", "y", "z"]:
        for r, sim_result in enumerate(sim_results):
            induced_dipole_r = sim_result.data_handler.get_data("induced_dipole_" + a, error_if_missing=False)
            if induced_dipole_r is not None:
                np.save(os.path.join(output_dir, f"run{r}_induced_dipole_{a}.npy"),
                        induced_dipole_r)
                logger.info(f"Saved induced dipole data for {a}-direction to {output_dir}run{r}_induced_dipole_{a}.npy")