import yaml
from pathlib import Path

from rtest.config.config_schema import InputConfigModel
from rtest.config.simulation_config import SimulationConfig
from rtest.methods.shared.pulse import Pulse
from rtest.methods.shared.calculable import Calculable
from rtest.cubefile.cubefile_generator import CubefileGenerator
from importlib.resources import files
import logging

logger = logging.getLogger("rtest.config.input")

class InputConfig(SimulationConfig):
  """
  Internal config for main.py.
  
  Extends SimulationConfig with YAML loading and adds self.simulation_method for main.py use.
  **Not meant for library users. Use SimulationConfig instead.**
  
  Usage example (main.py):
      ```python
      config = InputConfig.from_yaml("input.yaml")
      # or:
      # config = InputConfig()
      # config.load("input.yaml")
      if config.simulation_method == "hf":
          results = tdhf(config)
      ```
  """
  
  yaml_path: str | None
  simulation_method: str
  _fully_initialized: bool = False
  
  def __init__(self):
    """Empty init.
    
    To initialize from YAML, use 
    
    ```python
    config = InputConfig.from_yaml(yaml_path)
    ```
    or
      
    ```python
    config = InputConfig()
    config.load(yaml_path)
    ```
    """
    self._fully_initialized = False
  
  @staticmethod
  def from_simulation_config(sim_config: SimulationConfig, simulation_method: str) -> "InputConfig":
    """
    Create InputConfig from an existing SimulationConfig instance.
    """
    input_config = InputConfig()
    for key, value in sim_config.__dict__.items():
      setattr(input_config, key, value)
    input_config.simulation_method = simulation_method
    input_config._fully_initialized = True
    return input_config
    
  
  def load(self, yaml_path: str | Path = "input.yaml", do_validation: bool = True) -> "InputConfig":
    """
    Load configuration from a YAML file.
    
    Args:
        yaml_path: Path to the YAML configuration file
        do_validation: Whether to validate the config with Pydantic
    Returns:
        Loaded InputConfig instance
    """
    if self._fully_initialized:
      raise RuntimeError("InputConfig is already initialized. Create a new instance to load a different config.")
    self._load_from_yaml(yaml_path, do_validation)
    return self
  
  @classmethod
  def from_yaml(cls, yaml_path: str = "input.yaml", do_validation: bool = True) -> "InputConfig":
    """
    Load configuration from a YAML file.
    
    Args:
        yaml_path: Path to the YAML configuration file
        do_validation: Whether to validate the config with Pydantic
        
    Returns:
        Loaded InputConfig instance
        
    Example:
        # In main.py
        config = InputConfig.from_yaml("input.yaml")
        if config.simulation_method == "hf":
            results = tdhf(config)
    """
    config = cls()
    config._load_from_yaml(yaml_path, do_validation)
    return config
    
  def _load_from_yaml(self, yaml_path: str | Path, do_validation: bool) -> None:
    """Internal method to load and parse YAML configuration.
    
    Sets `self.yaml_path`, `self.run_id`, and `self._fully_initialized`.
    """
    self.run_id = self._generate_run_id()
    
    # Convert to Path object for flexible handling
    yaml_path = Path(yaml_path)
    
    # Load YAML file
    try:
      with open(yaml_path, "r") as f:
        config_dict = yaml.safe_load(f)
    except FileNotFoundError:
      with open("input.template.yaml", "r") as f:
        config_dict = yaml.safe_load(f)
    
    # Parse and validate
    if do_validation:
      pydantic_model = self.input_validation(config_dict=config_dict)
      self._load_from_pydantic_model(model=pydantic_model)
    else:
      self._load_from_dict(config_dict=config_dict)
    self.yaml_path = str(yaml_path)
    self._fully_initialized = True
  
  def _load_from_pydantic_model(self, model: InputConfigModel):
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
    self.calculables = []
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
  
  def to_yaml(self) -> str:
    """
    Serialize the InputConfig to a YAML string.
    """
    # For simplicity, we can convert the dataclass to a dict and then dump it as YAML.
    # We should exclude any non-serializable fields (like cubefile_generator).
    serializable_dict = {k: v for k, v in self.__dict__.items() if k not in ['cubefile_generator']}
    yaml_str = yaml.dump(serializable_dict)
    # add comment to top of the YAML stating that it's not equivalent to an input.yaml and is meant for reference only
    yaml_str = "# This YAML is a reference representation of the InputConfig. It is not meant to be used and won't necessarily work as an actual input.yaml file.\n" + yaml_str
    return yaml_str
  
  def _load_from_dict(self, config_dict: dict) -> None:
    """
    Load configuration from a dictionary without validation.
    """
    for key, value in config_dict.items():
      setattr(self, key, value)
    
  def input_validation(self, config_dict) -> InputConfigModel:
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
    reference_molecules_yaml = files('rtest.definitions').joinpath('reference_molecules.yaml')
    with reference_molecules_yaml.open('r') as f:
      reference_molecules = yaml.safe_load(f)
    if ref_molecule_name in reference_molecules:
      return reference_molecules[ref_molecule_name]
    else:
      raise ValueError(f"Reference molecule '{ref_molecule_name}' not found in reference_molecules.yaml.")
  
  def set_new_run_id(self) -> str:
    """
    Generate a new unique run ID.
    """
    self.run_id = self._generate_run_id()
    return self.run_id

  def validate(self) -> None:
    """
    Extend the parent validate method to ensure the config is valid.
    """
    if not self._fully_initialized:
      raise RuntimeError("InputConfig is not fully initialized. Load from YAML before usage. See InputConfig.load() or InputConfig.from_yaml().")
    super().validate()