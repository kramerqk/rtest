from methods.config.input_config import InputConfig
from methods.tdhf.td_hf import td_hf_simulation
from methods.tddft.td_dft import td_dft_simulation
from plotting.plotter import Plotter
import utils.custom_logging as c_logger
import logging



if __name__ == "__main__":
  c_logger.setup_logging(verbosity=2)
  ic = InputConfig(yaml_path="input.yaml", do_input_validation=True).load()
  # Setup Logging & Warnings
  c_logger.setup_logging(ic.verbosity)
  logger = logging.getLogger("MAIN")
  
  logger.info(f"Starting simulation. Method: [bold cyan]{ic.simulation_method}[/]", extra={"markup": True})
  match ic.simulation_method:
    case "hf" | "dft":
      result = td_hf_simulation(ic)
    case "dft_not_von_neumann":
      result = td_dft_simulation(ic)
    case _:
      raise ValueError(f"Unknown simulation method: {ic.simulation_method}. Expected 'hf', 'dft', or 'dft_not_von_neumann'.")

  # TODO: Implement general plotter
  # plotter = Plotter()
  # """
  #   The 'result' dictionary has the following structure
  #   where the 'v1', ... are the calculated values
  #   {
  #       induced_dipole: [v1, v2, v3, ...],
  #       energy: [...]
  #   }
  #   """
  # #for observable in result:
  # #  plotter.plot_observable(observable, result[observable], ic)

