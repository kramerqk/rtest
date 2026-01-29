import yaml

from tdhf.config.config_schema import InputConfigModel
from tdhf.methods.shared.pulse import Pulse
from tdhf.methods.shared.calculable import Calculable
from tdhf.cubefile.cubefile_generator import CubefileGenerator
import uuid
from datetime import datetime
# from config.reference_molecules import reference_molecules

import logging
# 1. Get Logger
logger = logging.getLogger("INPUT_CONFIG")

class InputConfig:
  simulation_method: str | None
  log_level: str | None
  molecule: str | None
  basis: str | None
  dt: float | None
  timeframe: float | None
  pulses: list[Pulse] | None
  # observable_cfgs: list[ObservableCfg] | None
  calculables: list[Calculable] | None
  # observables_data: list[ObservableData] | None
  approximate_absorption_spectrum: bool | None
  calculate_absorption_spectrum: bool | None
  extrapolate_induced_dipole: dict | None  # {"enabled": bool, "steps_beyond_timeframe": int}
  # eom: str
  propagation_method: str | None
  save: bool | None
  frames_interval: int | None
  cubefile_generator: CubefileGenerator | None
  run_id: str | None
  
  def __init__(
    self, 
    yaml_path = "input.yaml", 
    do_input_validation = True,
    ):
    self.yaml_path = yaml_path
    self.do_input_validation = do_input_validation
    # Initialize attributes with empty values to avoid attribute errors
    # These will be populated in load() (if needed)
    self.simulation_method = None
    self.log_level = None
    self.molecule = None
    self.basis = None
    self.dt = None
    self.timeframe = None
    self.pulses = []
    # self.observable_cfgs = []
    self.calculables = []
    # self.observables_data = []
    self.approximate_absorption_spectrum = None
    self.calculate_absorption_spectrum = None
    self.extrapolate_induced_dipole = None
    # self.eom = None
    self.propagation_method = None
    self.save = False
    self.frames_interval = None
    self.cubefile_generator = None
    
  def load(self) -> "InputConfig":
    """
    Load configuration from a YAML file.
    Returns:
        self: The InputConfig instance with loaded configuration.
    """
    
    # set run_id using a unique identifier, e.g., timestamp or UUID
    self.run_id = self.new_run_id()
    # Load dict from input.yaml, if not exists fall back to input.template.yaml
    
    try:
      with open("input.yaml", "r") as f:
        config_dict = yaml.safe_load(f)
    except FileNotFoundError:
      with open("input.template.yaml", "r") as f:
        config_dict = yaml.safe_load(f)
    
    if self.do_input_validation:
      pydantic_model = self.input_validation(config_dict=config_dict)
      self.load_from_pydantic_model(model=pydantic_model)
    else:
      self.load_from_dict(config_dict=config_dict)

    return self
  
  def load_from_pydantic_model(self, model: InputConfigModel):
    """
    Load configuration from a validated Pydantic model.
    """
    
    # -- Simulation --
    self.simulation_method = model.simulation.method
    self.log_level = model.simulation.log_level

    # -- System --
    if model.system.reference_molecule is not None:
      # Get default coordinates for molecule
      self.molecule = self._get_reference_molecule(ref_molecule_name=model.system.reference_molecule)
      logger.info(f"\"{self.molecule}\" loaded as reference molecule.")
    else:
      # coordinates were given directly
      self.molecule = model.system.molecule
    self.basis = model.system.basis

    # Time options
    self.dt = model.time.dt
    self.timeframe = model.time.timeframe
    
    # Cubefile options
    self.save = model.cubefile.save
    if self.save:
      self.frames_interval = model.cubefile.frames_interval
      filename = model.cubefile.filename
      self.cubefile_generator = CubefileGenerator(outfile=filename, run_id=self.run_id)

    # Laser options
    self.pulses = []
    for pulse_key, pulse in model.laser.pulses.gaussian_pulses.items():
      axes = ["x", "y", "z"]
      for i, axis_v in enumerate(pulse.axis):
        if axis_v != 0:
          a = axes[i]
          pulse_i = Pulse(
            user_name=pulse_key,
            intensity=pulse.intensity * axis_v,
            standard_dev=pulse.standard_deviation,
            center=pulse.center,
            timing=pulse.timing,
            axis=a,
          )
          self.pulses.append(pulse_i)
      
    # Analysis

    self.approximate_absorption_spectrum = model.analysis.approximate_absorption_spectrum # TODO make this a calculable
    self.calculate_absorption_spectrum = model.analysis.calculate_absorption_spectrum # TODO make this a calculable
    
    if model.analysis.extrapolate_induced_dipole is not None:
      self.extrapolate_induced_dipole = {
        "enabled": model.analysis.extrapolate_induced_dipole.enabled,
        "steps_beyond_timeframe": model.analysis.extrapolate_induced_dipole.steps_beyond_timeframe
      }
    else:
      self.extrapolate_induced_dipole = None

    # Observables
    # self.observables_data = []
    for obs_key, observable in model.analysis.observables.items():
      # observable_i_cfg = ObservableCfg(
      #   user_name=obs_key,
      #   observable_type=observable.type,
      #   calculation_mode=observable.calculation_mode,
      #   calculation_delays=observable.calculation_delays,
      #   calculation_intervals=observable.calculation_intervals,
      #   calculation_times=observable.calculation_times,
      # )
      # self.observable_cfgs.append(observable_i_cfg)
      # observable_i = ObservableData(
      #   cfg=observable_i_cfg,
      # )
      calculable = Calculable(
        user_name=obs_key,
        name=observable.type,
        calculation_mode=observable.calculation_mode,
        calculation_delays=observable.calculation_delays,
        calculation_intervals=observable.calculation_intervals,
        calculation_times=observable.calculation_times,
      )
      self.calculables.append(calculable)
      # self.observables_data.append(observable_i)

    # Equation of motion
    # self.eom = model.equation_of_motion

    # Propagation options
    self.propagation_method = model.propagation.method
    propagation_types = {
      "forward_euler": "rk",
      "explicit_midpoint": "rK",
      "heun": "rk",
      "rk4": "rk",
      "euler_heun": "adaptive_rk",
      "fehlberg": "adaptive_rk",
      "magnus": "magnus"
    }
    self.propagation_type = propagation_types[self.propagation_method]

  # def load_from_dict(self, config_dict):
  #   """
  #   Load configuration from a dictionary without validation.
  #   """
  #   # Simulation options
  #   self.simulation_method = config_dict["simulation"]["method"]
  #   self.verbosity = config_dict["simulation"]["verbosity"]
  #   # System definition
  #   # Check if refernce molecule is given
  #   ref_molecule = config_dict["system"].get("reference_molecule", "")
  #   if len(ref_molecule) > 0:
  #     # get the reference molecule string from "definitions/reference_molecules.yaml"
  #     self.molecule = yaml.safe_load(open("definitions/reference_molecules.yaml", "r"))[ref_molecule]
  #     logger.info(f"\"{self.molecule}\" loaded as reference molecule.")
  #   else:
  #     self.molecule = config_dict["system"]["molecule"]
  #   self.basis = config_dict["system"]["basis"]

  #   # Time options
  #   self.dt = config_dict["time"]["dt"]
  #   self.timeframe = config_dict["time"]["timeframe"]

  #   # Laser options
  #   self.pulses = []
  #   for pulse_key in config_dict["laser"]:
  #     pulse = config_dict["laser"][pulse_key]
  #     pulse_i = Pulse(
  #       intensity=float(pulse["intensity"]),  # Ensure it's a float
  #       standard_dev=float(pulse["standard_deviation"]),
  #       center=float(pulse["center"]),
  #       timing=float(pulse["timing"]),
  #       axis=pulse["axis"],
  #     )
  #     self.pulses.append(pulse_i)

  #   # Observables
  #   self.observables_data = []
  #   for obs_key in config_dict["observables"]:
  #     observable = config_dict["observables"][obs_key]  # Get the actual observable dict
  #     observable_i_cfg = ObservableCfg(
  #       user_name=obs_key,
  #       calculation_mode=("all" if ("calculation_intervals" not in observable and "calculation_times" not in observable) else "defined_times"),
  #       calculation_intervals=observable["calculation_intervals"], 
  #       calculation_delays=observable["calculation_delays"],
  #       calculation_times=observable["calculation_times"],
  #       observable_type=observable["type"],
  #       )
  #     observable_i = ObservableData(
  #       config=observable_i_cfg,
  #     )
  #     self.observables_data.append(observable_i)

  #   # Equation of motiona asdas
  #   # self.eom = config_dict["equation_of_motion"]

  #   # Propagation options
  #   self.propagation_method = config_dict["propagation"]["method"]

  #   # Cubefile options
  #   self.save = config_dict["cubefile"]["save"] is not None
  #   if self.save:
  #     self.frames_interval = config_dict["cubefile"]["frames_interval"]
  #     self.density_cutoff = config_dict["cubefile"]["cutoff"]
  #     filename = config_dict["cubefile"].get("filename", "density")  # default filename
  #     self.cubefile_generator = CubefileGenerator(filename)
  
  def input_validation(self, config_dict):
    """
    Validate the input configuration using Pydantic models.
    
    Returns:
        pydantic_model: Validated input configuration model of type `InputConfigModel`.
    """
    pydantic_model = InputConfigModel.model_validate(config_dict)
    return pydantic_model
  
  def _get_reference_molecule(self, ref_molecule_name):
    """
    Get the reference molecule string from "definitions/reference_molecules.yaml".
    """
    from importlib.resources import files
    reference_molecules_yaml = files('tdhf.definitions').joinpath('reference_molecules.yaml')
    with reference_molecules_yaml.open('r') as f:
      reference_molecules = yaml.safe_load(f)
    if ref_molecule_name in reference_molecules:
      return reference_molecules[ref_molecule_name]
    else:
      raise ValueError(f"Reference molecule '{ref_molecule_name}' not found in reference_molecules.yaml.")
  
  def new_run_id(self) -> str:
    """
    Generate a new unique run ID.
    """
    self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return self.run_id
