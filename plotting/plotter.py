#import helpers.plot_functions
from typing import List
import matplotlib.pyplot as plt

from methods.tdhf.td_hf import SimulationResults

class SimulationPlotData:
  def __init__(self, dipole_figures: List[plt.Figure]):
    self.dipole_figures = dipole_figures

class Plotter:
  results: List[SimulationResults]
  run_data: List[SimulationPlotData]
  
  def __init__(self, results: List[SimulationResults]):
    self.results = results

  def create_figure(self, observable) -> plt.Figure:
    pass
  
  def plot_all(self, observable):
    dipole_figures = []
    for result in self.results:
      fig = self.create_figure(observable)
      dipole_figures.append(fig)

  def plot_observable(self, observable, data_list, ic):
    #list_to_plot = plot_functions["observable_type"](data_list)
    # fig, axes = # TODO: do this
    # NOTE: 'ic' is used to calculate the time between x-values using 'dt', 'timeframe' and 'calculation_interval'
    pass