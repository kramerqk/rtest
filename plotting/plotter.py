#import helpers.plot_functions
from typing import List
import matplotlib.pyplot as plt
from methods.config.input_config import InputConfig
import methods.shared.data as Data

from methods.tdhf.td_hf import SimulationResults

# units_dict = {
#     "AU": "a.u.",
#     "TIME": "time",
# }



class PlotData:
  """"
  Holds the data for one of the graphs to be plotted.
  """
  
  axes_names: List[str]
  axes_units: List[str]
  data: Data.Data
  
  def __init__(self, axes_names: List[str], axes_units: List[str], data: Data.Data):
    self.axes_names = axes_names
    self.axes_units = axes_units
    self.data = data
    
    # validate
    
    if len(axes_names) != len(axes_units):
      raise ValueError("Length of axes_names and axes_units must be the same.")

class IndividualPulsePlotData(PlotData):
  user_name: str
  timing: float
  
  def __init__(self, pulse_user_name: int, axes_names: List[str], axes_units: List[str], data: Data.Data):
    super().__init__(axes_names, axes_units, data)
    self.pulse_user_name = pulse_user_name

def prepare_plot_data(results: SimulationResults, ic: InputConfig) -> List[PlotData]:
  """
  Select to-be-plotted data from the simulation results based on the input configuration.
  """
  plot_data_list: List[PlotData] = []

  # Pick out to-be-plotted data based from results
  
  # absorption spectrum
  # if ic.calculate_absorption_spectrum:
  #   absorption_spectrum = results.data_handler.get_data(name="absorption_spectrum", error_if_missing=True, type="Data")
  #   plot_data_list.append(PlotData(axes_names=["frequency", "absorption_spectrum"], axes_units=["a.u.", "a.u."], data=absorption_spectrum))
    
  # observables
  for calculable in ic.calculables:
      match calculable.name:
        # case type starts with induced_dipole
        case "induced_dipole_x" | "induced_dipole_y" | "induced_dipole_z":
          axis = calculable.name[-1]  # get x/y/z
          dipole_data = results.data_handler.get_data(name=calculable.name, error_if_missing=True, type="Data")
          plot_data_list.append(PlotData(axes_names=["time", f"induced_dipole_{axis}"], axes_units=["a.u.", "a.u."], data=dipole_data))
  
  # laser
  # TODO for each pulse add plot data containing peak + surrounding values 
  # (walk left and right until value < threshold, e.g. 1% of peak)
  if ic.pulses:
    # TODO calculate data array for each pulse individually and store them too as a PulsePlotData so they can be overlayed in the plot
    pulse_history: Data = results.data_handler.get_data(name="pulse_history", error_if_missing=True, type="Data") # [t, [p1(t), p2(t), ...]]
    for i, pulse in enumerate(ic.pulses):
      # extract data for this pulse
      pulse_data = Data.Data(name=f"pulse_{i}")
      for point in pulse_history.get_data():
        t = point[0]
        pulse_value = point[1][i]  # get the i-th pulse value at time t
        pulse_data.add_data_point([t, pulse_value], check_duplicate_points=False)
      
      plot_data_list.append(IndividualPulsePlotData(
        pulse_user_name=pulse.user_name,
        axes_names=["time", "a.u."],
        axes_units=["a.u.", "a.u."],
        data=pulse_data
      ))
  
  return plot_data_list
  
def plot_results(plot_data_list: List[PlotData]):
  """
  Plot the given plot data.
  """
  # TODO define plot sizes, f.e. big_plot = (10, 6), small_plot = half_size of big_plot, etc.
  # such that f.e. we can plot small individual pulse plots underneith a big plot showing
  # combined field such that big-plot-space has to be allocated n/4 times where n is #pulses
  # TODO for every pulse timing, plot around that timing in one plot:
  # - combined field
  # - the pulse itself?
  # - induced dipole and/or other observables
  print("Plotting results...")
  print(f"plot_data_list has {len(plot_data_list)} items.")
  print(f"plot_data_list: {[plot_data.data.name for plot_data in plot_data_list]}")
  for plot_data in plot_data_list:
    data: Data.Data = plot_data.data
    # TODO implement more than 2 dimensional plots
    x_values = [point[0] for point in data._data]
    y_values = [point[1] for point in data._data]
    
    plt.figure()
    plt.plot(x_values, y_values)
    plt.xlabel(f"{plot_data.axes_names[0]} / {plot_data.axes_units[0]}")
    plt.ylabel(f"{plot_data.axes_names[1]} / {plot_data.axes_units[1]}")
    plt.title(f"{plot_data.axes_names[1]} vs {plot_data.axes_names[0]}")
    plt.grid()
    plt.show()

def plot_simulation_results(results: SimulationResults, ic: InputConfig):
  """
  Prepare and plot the simulation results based on the input configuration.
  """
  plot_data_list = prepare_plot_data(results, ic)
  plot_results(plot_data_list)