import yaml

# TODO: define reference molecules table

from methods.pulse import Pulse
from methods.observable import Observable
from output.cubefile_generator import CubefileGenerator
# from config.reference_molecules import reference_molecules


class InputConfig:
  def __init__(self, yaml_path = "input.yaml", do_input_validation = True):
    self.yaml_path = yaml_path
    self.do_input_validation = do_input_validation
    
  def load(self):
    # Load from input.yaml, if not exists fall back to input.template.yaml
    try:
      with open("input.yaml", "r") as f:
        ic = yaml.safe_load(f)
    except FileNotFoundError:
      with open("input.template.yaml", "r") as f:
        ic = yaml.safe_load(f)

    # TODO: input validation
    if self.do_input_validation:
      self.input_validation()

    # Simulation options
    self.simulation_method = ic["simulation"]["method"]
    self.verbosity = ic["simulation"]["verbosity"]

    # System definition
    # Check if refernce molecule is given
    ref_molecule = ic["system"].get("reference_molecule", "")
    if len(ref_molecule) > 0:
      # get the reference molecule string from "config/reference_molecules.yaml"
      self.molecule = yaml.safe_load(open("config/reference_molecules.yaml", "r"))[ref_molecule]
      print(f"\"{self.molecule}\" loaded as reference molecule.")
    else:
      self.molecule = ic["system"]["molecule"]
    self.basis = ic["system"]["basis"]

    # Time options
    self.dt = ic["time"]["dt"]
    self.timeframe = ic["time"]["timeframe"]

    # Laser options
    self.pulses = []
    for pulse_key in ic["laser"]:
      pulse = ic["laser"][pulse_key]
      pulse_i = Pulse(
        intensity=float(pulse["intensity"]),  # Ensure it's a float
        standard_dev=float(pulse["standard_deviation"]),
        center=float(pulse["center"]),
        timing=float(pulse["timing"]),
        axis=pulse["axis"],
      )
      self.pulses.append(pulse_i)

    # Observables
    self.observables = []
    for obs_key in ic["observables"]:
      observable = ic["observables"][obs_key]  # Get the actual observable dict
      observable_i = Observable(observable["calculation_interval"], observable["type"])
      self.observables.append(observable_i)

    # Equation of motiona asdas
    # self.eom = ic["equation_of_motion"]

    # Propagation options
    self.propagation_method = ic["propagation"]["method"]

    # Cubefile options
    self.save = ic["cubefile"]["save"] is not None
    if self.save:
      self.frames_interval = ic["cubefile"]["frames_interval"]
      self.density_cutoff = ic["cubefile"]["cutoff"]
      filename = ic["cubefile"].get("filename", "density")  # default filename
      self.cubefile_generator = CubefileGenerator(filename)
  
  def input_validation(self):
    # TODO: implement input validation
    pass