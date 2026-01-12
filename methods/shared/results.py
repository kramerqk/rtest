from matplotlib.pylab import copy
from methods.shared.data import DataHandler
from config.input_config import InputConfig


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

class AnalysisResults(SimulationResults):
  """
  Class to hold analysis results derived from simulation results.
  
  Inherits from SimulationResults.
  """
  
  input_config: InputConfig
  data_handler: DataHandler
  
  def __init__(self, super_object: SimulationResults):
    self.input_config = super_object.input_config
    self.data_handler = super_object.data_handler