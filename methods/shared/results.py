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
  
def further_analysis(ic: InputConfig, sim_results: SimulationResults): # TODO change to potentially a List[SimulationResults]
  """
  Calculate f.e. absorption spectra or other derived results from the data and observables stored during the simulation.
  """
  pass
  # TODO
  # if ic.calculate_absorption_spectrum:

    # # FORUIER TRANSFORM OF DIPOLE SIGNAL TO GET ABSORPTION SPECTRUM

    # nt = len()

    # induced_dipoles_w = fft(np.array([induced_dipole_at_time_t for val in sim_results.data_handler.get_data("induced_dipole_z")]))
    # field_w = fft(np.array([val[2](=tuple of fields) for val in observable_values]))[1 : nt // 2]
    # w = (fftfreq(n=nt))[1 : nt // 2] * ((2 * np.pi) / ic.dt)  # angular frequency
    # # w = fftfreq(len(time), cfg.dt)

    # # TODO reference to hf

    # ha_to_ev = 27.2114
    # speed_of_light = 137.03599908410834
    # spec = ((4.0 * w * np.pi) / speed_of_light) * np.imag(induced_dipoles_w / field_w)

    # # Plotting data
    # fig, axes = plt.subplots(1, 2, figsize=(10, 4))  # (rows, cols)

    # axes[0].plot(time, [val[1] for val in observable_values])
    # axes[0].set_xlabel("time / a.u.")
    # axes[0].set_ylabel("induced dipole / a.u.")

    # axes[1].plot(w[:100] * ha_to_ev, spec[:100])
    # axes[1].axvline(18.67125, color="black", linestyle="--", label="LR-TDHF")
    # axes[1].set_xlabel("energy / eV")
    # axes[1].set_ylabel("relative intensity / arb. unit")
    # axes[1].legend()

    # plt.tight_layout()
    # plt.show()

