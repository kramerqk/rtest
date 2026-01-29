from typing import List

from matplotlib import pyplot as plt
from analysis.results_analysis import further_analysis
from methods.shared.results import SimulationResults
from config.input_config import InputConfig
from config.globals import write_js_config
from methods.tdhf.td_hf import tdhf
from methods.tddft.td_dft import td_dft_simulation
from plotting.plotter import plot_simulation_results
from results.results import save_results, save_figure
import utils.custom_logging as c_logger
import logging



if __name__ == "__main__":
  c_logger.setup_logging(verbosity=2)
  
  # Generate JavaScript config from Python globals (ensures visualization uses correct paths)
  write_js_config()
  
  ic = InputConfig(yaml_path="input.yaml", do_input_validation=True).load()
  # Setup Logging & Warnings
  c_logger.setup_logging(ic.verbosity)
  logger = logging.getLogger("MAIN")
  
  logger.info(f"Starting simulation. Method: [bold cyan]{ic.simulation_method}[/]", extra={"markup": True})
  match ic.simulation_method:
    case "hf" | "dft":
      results: List[SimulationResults] = tdhf(ic)
    case "dft_not_von_neumann":
      results: SimulationResults = td_dft_simulation(ic)
    case _:
      raise ValueError(f"Unknown simulation method: {ic.simulation_method}. Expected 'hf', 'dft', or 'dft_not_von_neumann'.")
    
  analysis_results = further_analysis(ic, results)
  save_results(analysis_results, results, ic)
  fig: plt.Figure = plot_simulation_results(analysis_results, ic)
  plt.show()
  logger.warning("Saving figure, don't quit...")
  save_figure(fig, ic, filename="simulation_results.png", dpi=1000)