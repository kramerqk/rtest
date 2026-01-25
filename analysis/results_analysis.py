import numpy as np
from config.input_config import InputConfig
from methods.shared.results import SimulationResults, AnalysisResults
from scipy.fft import fft, fftfreq
import methods.shared.globals as globals
from methods.shared.data import Data, DataHandler
from methods.shared.extrapolate import damped_cos_extrapolate

def further_analysis(ic: InputConfig, sim_results: SimulationResults) -> AnalysisResults: # TODO change to potentially a List[SimulationResults]
  """
  Calculate f.e. absorption spectra or other derived results from the data and observables stored during the simulation.
  """
  # TODO
  # we calculate absorption spectrum here from the formula given in mueller et al (https://doi.org/10.1002/jcc.26412) formula 14
  #   alpha_ij(ω) = my_j(ω)/E_i(ω) (approximation, no 3 runs)
  #   and we calculate only the trace of alpha to get the absorption spectrum

  analysis_results = AnalysisResults(super_object=sim_results)

  if ic.calculate_absorption_spectrum:
    
    # FORUIER TRANSFORM OF DIPOLE SIGNAL TO GET ABSORPTION SPECTRUM

    nt = len(sim_results.data_handler.get_data("absorption_induced_dipole_x", type="List", error_if_missing=True))
    
    # List of values: [induced_dipole]
    # TODO use extrapolated if available
    induced_dipole_x = [val[1] for val in sim_results.data_handler.get_data("absorption_induced_dipole_x", type="List", error_if_missing=True)]
    induced_dipole_y = [val[1] for val in sim_results.data_handler.get_data("absorption_induced_dipole_y", type="List", error_if_missing=True)]
    induced_dipole_z = [val[1] for val in sim_results.data_handler.get_data("absorption_induced_dipole_z", type="List", error_if_missing=True)]
    
    # List of Lists of values: [[time, [pulses_r]]]
    pulse_history_x = sim_results.data_handler.get_data("pulse_history_x", type="List", error_if_missing=True)
    pulse_history_y = sim_results.data_handler.get_data("pulse_history_y", type="List", error_if_missing=True)
    pulse_history_z = sim_results.data_handler.get_data("pulse_history_z", type="List", error_if_missing=True)
    
    # total field applied (sum of all pulses) - List of values: [field]
    field_x = [sum(val[1]) for val in pulse_history_x]
    field_y = [sum(val[1]) for val in pulse_history_y]
    field_z = [sum(val[1]) for val in pulse_history_z]
    
    field_x_exists = len(pulse_history_x[0][1]) > 0 if len(pulse_history_x) > 0 else False
    field_y_exists = len(pulse_history_y[0][1]) > 0 if len(pulse_history_y) > 0 else False
    field_z_exists = len(pulse_history_z[0][1]) > 0 if len(pulse_history_z) > 0 else False
    
    induced_dipole_x_fft = fft(np.array(induced_dipole_x))[1 : nt // 2] 
    induced_dipole_y_fft = fft(np.array(induced_dipole_y))[1 : nt // 2] # list of lists: [[time, dipole_y]]
    induced_dipole_z_fft = fft(np.array(induced_dipole_z))[1 : nt // 2] # list of lists: [[time, dipole_z]]
    
    field_x_fft = fft(np.array([sum(val[1]) for val in pulse_history_x]))[1 : nt // 2] # list of lists: [[time, [field_x_components]]]
    field_y_fft = fft(np.array([sum(val[1]) for val in pulse_history_y]))[1 : nt // 2] # list of lists: [[time, [field_y_components]]]
    field_z_fft = fft(np.array([sum(val[1]) for val in pulse_history_z]))[1 : nt // 2] # list of lists: [[time, [field_z_components]]]

    # print(f"field_x: {field_x_fft[:10]} ...")
    # print(f"field_y: {field_y_fft[:10]} ...")
    # print(f"field_z: {field_z_fft[:10]} ...")

    alpha_trace_list = []
    for i, exists in enumerate([field_x_exists, field_y_exists, field_z_exists]):
      if exists:
        match i:
          case 0:
            induced_dipole_fft = induced_dipole_x_fft
            field_fft = field_x_fft
          case 1:
            induced_dipole_fft = induced_dipole_y_fft
            field_fft = field_y_fft
          case 2:
            induced_dipole_fft = induced_dipole_z_fft
            field_fft = field_z_fft
        
        alpha_ii = induced_dipole_fft / field_fft
        alpha_trace_list.append(alpha_ii)

    if len(alpha_trace_list) == 0:
      # set to zero array
      alpha_trace = np.zeros_like(induced_dipole_x_fft)
    alpha_trace = sum(alpha_trace_list) / 3.0  # average over x,y,z
    
    w = (fftfreq(n=nt))[1 : nt // 2] * ((2 * np.pi) / ic.dt)  # angular frequency

    # TODO reference to hf

    spec = ((4.0 * w * np.pi) / globals.SPEED_OF_LIGHT) * np.imag(alpha_trace)
    
    # store absorption spectrum data
    
    analysis_results.data_handler.add_data(
      data=Data(
        name="absorption_spectrum",
        data=[[[w[i], w[i] * globals.HA_TO_EV], spec[i]] for i in range(len(w))],
      )
    )
  
  if ic.pulses is not None and len(ic.pulses) > 0:
    # store field_fft data
    
    pulse_history_x = sim_results.data_handler.get_data("pulse_history_x", type="List", error_if_missing=False)
    pulse_history_y = sim_results.data_handler.get_data("pulse_history_y", type="List", error_if_missing=False)
    pulse_history_z = sim_results.data_handler.get_data("pulse_history_z", type="List", error_if_missing=False)
    
    nt = len(pulse_history_x) if pulse_history_x is not None else (len(pulse_history_y) if pulse_history_y is not None else (len(pulse_history_z) if pulse_history_z is not None else 0))
    
    field_x = [sum(val[1]) for val in pulse_history_x] if pulse_history_x is not None else []
    field_y = [sum(val[1]) for val in pulse_history_y] if pulse_history_y is not None else []
    field_z = [sum(val[1]) for val in pulse_history_z] if pulse_history_z is not None else []
    
    field_x_fft = fft(np.array(field_x))[1 : nt // 2] if len(field_x) > 0 else None
    field_y_fft = fft(np.array(field_y))[1 : nt // 2] if len(field_y) > 0 else None
    field_z_fft = fft(np.array(field_z))[1 : nt // 2] if len(field_z) > 0 else None
    
    w = (fftfreq(n=nt))[1 : nt // 2] * ((2 * np.pi) / ic.dt)  # angular frequency
    
    if field_x_fft is not None:
      analysis_results.data_handler.add_data(
        data=Data(
          name="laser_field_x_spectrum",
          data=[[[w[i], w[i] * globals.HA_TO_EV], field_x_fft[i]] for i in range(len(w))],
        )
      )
    if field_y_fft is not None:
      analysis_results.data_handler.add_data(
        data=Data(
          name="laser_field_y_spectrum",
          data=[[[w[i], w[i] * globals.HA_TO_EV], field_y_fft[i]] for i in range(len(w))],
        )
      )
    if field_z_fft is not None:
      analysis_results.data_handler.add_data(
        data=Data(
          name="laser_field_z_spectrum",
          data=[[[w[i], w[i] * globals.HA_TO_EV], field_z_fft[i]] for i in range(len(w))],
        )
      )


  # if ic.extrapolate_dipole_after_pulse:
  if ic.extrapolate_induced_dipole is not None and ic.extrapolate_induced_dipole["enabled"]:
    # DAMPED COSINE FIT AND EXTRAPOLATION OF DIPOLE SIGNAL AFTER PULSE TO REDUCE
    for calculable in ic.calculables:
      match calculable.name:
        # case type starts with induced_dipole
        case "induced_dipole_x" | "induced_dipole_y" | "induced_dipole_z":
          dipole_data = sim_results.data_handler.get_data(calculable.name, type="List", error_if_missing=True)
          times = [val[0] for val in dipole_data]
          dipole_values = [val[1] for val in dipole_data]

          # perform extrapolation
          ext_times, ext_dipole_values = damped_cos_extrapolate(
            time=times,
            value=dipole_values,
            n_terms=1,
            train_fraction=1,
            n_steps=ic.extrapolate_induced_dipole["steps_beyond_timeframe"], #TODO meake a user variable in yaml
          )
          print("length of ext times:", len(ext_times))
          
          # store extrapolated data
          analysis_results.data_handler.add_data(
            data=Data(
              name=f"{calculable.name}_extrapolated",
              data=[[ext_times[i], ext_dipole_values[i]] for i in range(len(ext_times))],
            )
          )
  return analysis_results
