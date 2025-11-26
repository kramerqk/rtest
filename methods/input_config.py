import yaml

# TODO: define reference molecules table

from methods.pulse import Pulse
from methods.observable import Observable
from output.cubefile_generator import CubefileGenerator


class InputConfig:
  def __init__(self):
    with open("../input.yaml", "r") as f:
      ic = yaml.safe_load(f)

    # TODO: input validation

    # Simulation options
    self.simulation_method = ic["simulation"]["method"]
    self.verbosity = ic["simulation"]["verbosity"]

    # System definition
    # Check if refernce molecule is given
    ref_molecule = ic["system"]["reference_molecule"]
    if len(ref_molecule) > 0:
      self.molecule = reference_molecules["ref_molecule"]
    else:
      self.molecule = ic["system"]["molecule"]
    self.basis = ic["system"]["basis"]

    # Time options
    self.dt = ic["time"]["dt"]
    self.timeframe = ic["time"]["timeframe"]

    # Laser options
    self.pulses = []
    for pulse in ic["laser"]:
      pulse_i = Pulse(
        pulse["intensity"],
        pulse["standard_deviation"],
        pulse["center"],
        pulse["timing"],
        pulse["axis"],
      )
      self.pulses.append(pulse_i)

    # Observables
    self.observables = []
    for observable in ic["observables"]:
      observable_i = Observable(observable["calculation_interval"], observable["type"])
      self.observables.append(observable_i)

    # Equation of motiona asdas
    self.eom = ic["equation_of_motion"]

    # Propagation options
    self.propagation_method = ic["propagation"]["method"]

    # Cubefile options
    self.save = ic["cubefile"]["save"] is not None
    if self.save:
      self.frames_interval = ic["cubefile"]["frames_interval"]
      self.density_cutoff = ic["cubefile"]["cutoff"]
      self.cubefile_generator = CubefileGenerator(ic["cubefile"]["filename"])
