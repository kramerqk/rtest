from typing import List
from matplotlib.pylab import copy
from tdhf.methods.shared.data import DataHandler
from tdhf.config.input_config import InputConfig


class SimulationResults:
  """
  Class to hold results from a simulation.
  
  Attributes:
    input_config (InputConfig): The input configuration used for the simulation.
    data_handler (DataHandler): The data handler containing simulation data. See `methods/shared/data.py` `DataHandler` for details.
  """
  
  input_config: InputConfig
  data_handler: DataHandler
  
  def __init__(self, input_config: InputConfig = None, data_handler: DataHandler = None):
    self.input_config = input_config
    self.data_handler = data_handler

  def __repr__(self):
    run_id = self.input_config.run_id if self.input_config else "unknown"
    method = getattr(self.input_config, 'simulation_method', 'unknown') if self.input_config else "unknown"
    
    repr_str = f"SimulationResults(run_id='{run_id}', method='{method}')\n"
    
    if self.data_handler:
      data_repr = repr(self.data_handler)
      # Indent the data handler repr
      indented = "\n".join("  " + line for line in data_repr.split("\n"))
      repr_str += indented
    else:
      repr_str += "  DataHandler(empty)"
    
    return repr_str

class AnalysisResults(SimulationResults):
  """
  Class to hold analysis results derived from simulation results.
  
  Inherits from SimulationResults.
  
  - :1 sim result: `.data_handler` is equal to data_handler returned by that sim, + with added analysis data
  
  - :multiple sim results: `.data_handler` contains analysis data, `.sim_data_handlers` contains the `DataHandler`'s from each sim
  """
  
  sim_input_configs: List[InputConfig]
  sim_data_handlers: List[DataHandler]
  data_handler: DataHandler
  
  def __init__(self, super_objects: List[SimulationResults]):
    self.sim_input_configs = [super_object.input_config for super_object in super_objects]
    self.sim_data_handlers = [super_object.data_handler for super_object in super_objects]
    self.data_handler = DataHandler()
  
  def __repr__(self):
    num_sims = len(self.sim_input_configs)
    repr_str = f"AnalysisResults(simulations={num_sims})\n"
    
    # Show analysis data
    if self.data_handler and self.data_handler._data_list:
      repr_str += "  Analysis Data:\n"
      for data in self.data_handler._data_list:
        repr_str += f"    • {data.name}: {len(data.get_data())} points\n"
    
    # Show simulation data summary
    if self.sim_data_handlers:
      repr_str += f"\n  Simulation Data ({num_sims} runs):\n"
      for i, handler in enumerate(self.sim_data_handlers):
        run_id = self.sim_input_configs[i].run_id if i < len(self.sim_input_configs) else f"run_{i}"
        num_datasets = len(handler._data_list) if handler else 0
        repr_str += f"    [{i}] {run_id}: {num_datasets} datasets\n"
    
    return repr_str.rstrip()