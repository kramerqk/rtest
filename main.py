from unittest import case
from methods.config.input_config import InputConfig
from methods.tdhf.td_hf import td_hf_simulation
#from methods.tddft.td_dft import td_dft_simulation
from plotting.plotter import Plotter

if __name__ == "__main__":
  ic = InputConfig(yaml_path="input.yaml", do_input_validation=True).load()
  print("Simulation method:", ic.simulation_method)
  match ic.simulation_method:
    case "hf":
      result = td_hf_simulation(ic)
    case "dft":
      #result = td_dft_simulation(ic)
      pass
    case _:
      raise ValueError(f"Unknown simulation method: {ic.simulation_method}. Expected 'hf' or 'dft'.")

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
