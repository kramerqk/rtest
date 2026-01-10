from methods.shared.data import DataHandler
from methods.config.input_config import InputConfig


class SimulationResults:
  """
  Class to hold results from a simulation.
  
  Attributes:
    input_config (InputConfig): The input configuration used for the simulation.
    data_handler (DataHandler): The data handler containing simulation data. See `methods/shared/data.py` `DataHandler` for details.
  """
  def __init__(self, input_config: InputConfig = None, data_handler: DataHandler = None):
    self.input_config = input_config
    self.data_handler = data_handler