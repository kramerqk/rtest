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
    repr_str = f"SimulationResults for run_id: {self.input_config.run_id}\n"
    repr_str += f"Data contained in self.data_handler:\n"
    repr_str += self.data_handler.__repr__()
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