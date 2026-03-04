import logging
from typing import List
from matplotlib import pyplot as plt
import numpy as np
from rtest.config.input_config import InputConfig
from rtest.config.globals import get_data_path, get_figures_path
from rtest.methods.shared.results import AnalysisResults, SimulationResults
import os

def save_results(analysis_results: AnalysisResults, sim_results: List[SimulationResults], ic: InputConfig) -> None:
    """
    Save the analysis results to disk.

    Parameters:
    - analysis_results: The results obtained from further_analysis.
    - sim_results: List of SimulationResults objects containing simulation data.
    - ic: InputConfig object containing configuration details.
    """
    import os
    import logging

    logger = logging.getLogger("rtest.results")
    output_dir = str(get_data_path(ic.run_id))
    os.makedirs(output_dir, exist_ok=True)

    # save numpy arrays
    
    data_saved = []
    
    for a in ["x", "y", "z"]:
        for r, sim_result in enumerate(sim_results):
            induced_dipole_r = sim_result.data_handler.get_data("induced_dipole_" + a, error_if_missing=False, return_type="List")
            if induced_dipole_r is not None:
                fname = f"{sim_result.input_config.run_id}_run{r}_induced_dipole_{a}.npy"
                np.save(os.path.join(output_dir, fname),
                        induced_dipole_r)
                # logger.info(f"Saved induced dipole data for {a}-direction to {output_dir}/{fname}")
                data_saved.append(fname)
                
    # save trace of density matrix if available
    for r, sim_result in enumerate(sim_results):
        trace_density_matrix = sim_result.data_handler.get_data("trace_density_matrix", error_if_missing=False, return_type="List")
        if trace_density_matrix is not None:
            fname = f"{sim_result.input_config.run_id}_run{r}_trace_density_matrix.npy"
            np.save(os.path.join(output_dir, fname),
                    trace_density_matrix)
            # logger.info(f"Saved trace of density matrix to {output_dir}/{fname}")
            data_saved.append(fname)

    logger.info(f"Saved data to {output_dir}: {data_saved}")
    
    # save input config to file for reference
    input_config_path = os.path.join(output_dir, f"{ic.run_id}_input_config.yaml")
    with open(input_config_path, "w") as f:
        f.write(ic.to_yaml())
    logger.info(f"Saved input configuration to {input_config_path}")
    
    # save absorption spectrum if available
    absorption_spectrum = analysis_results.data_handler.get_data(name="absorption_spectrum", error_if_missing=False, return_type="List")
    if absorption_spectrum is not None:
        # absorption_spectrum is list of [[[energy_Ha, energy_eV], rel_intensity, ...]]. 
        # Converting it to [[energy_Ha, energy_eV, rel_intensity], ...] for saving as numpy array
        absorption_spectrum = [[point[0][0], point[0][1], point[1]] for point in absorption_spectrum]
        fname = f"{ic.run_id}_absorption_spectrum.npy"
        np.save(os.path.join(output_dir, fname), absorption_spectrum)
        logger.info(f"Saved absorption spectrum to {output_dir}/{fname}")

def save_figure(fig: plt.Figure, ic: InputConfig, filename: str, dpi=1000) -> None:
    """
    Save a matplotlib figure to disk.

    Parameters:
    - fig: The matplotlib figure to save.
    - filename: The filename (including path) where the figure will be saved.
    """

    output_dir = str(get_figures_path(ic.run_id))
    os.makedirs(output_dir, exist_ok=True)
    fname = f"{ic.run_id}_{filename}"
    fig_path = os.path.join(output_dir, fname)
    fig.savefig(fig_path, dpi=dpi)
    logger = logging.getLogger("rtest.results")
    logger.info(f"Saved figure to {fig_path}")