"""
SimulationConfig - Lightweight configuration for library usage.

This class contains only the parameters needed to run a simulation,
without CLI-specific metadata like simulation_method.
"""

from datetime import datetime
from tdhf.methods.shared.pulse import Pulse
from tdhf.methods.shared.calculable import Calculable
from tdhf.cubefile.cubefile_generator import CubefileGenerator
from tdhf.config.config_schema import InputConfigModel

# default_pulses = [
#     Pulse(
#         user_name="default_pulse_x",
#         intensity=1e-5,
#         center=0.0,
#         timing=0.0,
#         standard_dev=0.05,
#         axis="x",
#     ),
#     Pulse(
#         user_name="default_pulse_y",
#         intensity=1e-5,
#         center=0.0,
#         timing=0.0,
#         standard_dev=0.05,
#         axis="y",
#     ),
#     Pulse(
#         user_name="default_pulse_z",
#         intensity=1e-5,
#         center=0.0,
#         timing=0.0,
#         standard_dev=0.05,
#         axis="z",
#     ),
# ]

# default_calculables = [
#     Calculable(
#         user_name="induced_dipole_default",
#         name="induced_dipole_x",
#     ),
#     Calculable(
#         user_name="induced_dipole_default",
#         name="induced_dipole_y",
#     ),
#     Calculable(
#         user_name="induced_dipole_default",
#         name="induced_dipole_z",
#     ),
# ]

class SimulationConfig:
  """
  Simulation configuration. See `SimulationConfig.create()` for simple usage.
  
  
  **Example**:
    ```python
    from tdhf import SimulationConfig, tdhf, SimulationResults
    # use config = SimulationConfig(...) for more options
    config = SimulationConfig.create(
        molecule="H2O",
        basis="6-31g**",
        dt=0.01,
        timeframe=150.0
    )
    # method can be "tdhf" or "dft"
    results: SimulationResults = tdhf(ic=config, method="tdhf")
    print(results.data_handler)
    print(results.data_handler.get_data("induced_dipole_x"))
    ```
  Args:
    molecule (str): Molecule geometry string. Example: "H 0 0 0; H 0 0 1" or "H2" or "H2O".
    basis (str): Basis set per pySCF naming conventions. Example: "sto-3g", "6-31g**", etc.
    dt (float): Time step size (a.u.)
    timeframe (float): Total simulation time (a.u.)
    propagation_method (str): Integration method. Example: "rk4"
    log_level (str): Logging level. Example: "INFO"
    pulses (list[Pulse]): List of external field pulses. See `Pulse` class for details.
    calculables (list[Calculable]): List of observables to calculate. See `Calculable` class for details.
    approximate_absorption_spectrum (bool): Calculate approximate spectrum (1 simulation sub-run) (mutually exclusive with calculate_absorption_spectrum)
    calculate_absorption_spectrum (bool): Calculate full spectrum (3 simulation sub-runs) (mutually exclusive with approximate_absorption_spectrum)
    extrapolate_induced_dipole (dict | None): Extrapolation settings if any. Example: {"enabled": True, "steps_beyond_timeframe": 100}
    save (bool): Save cube files, f.e. for visualization. True or False
    frames_interval (int | None): simulation-step interval for cube file frames, if saving cube files
    
  """
  
  # System definition
  molecule: str
  basis: str
  
  # Time integration
  dt: float
  timeframe: float
  propagation_method: str
  propagation_type: str
  
  # External fields
  pulses: list[Pulse]
  
  # Observables and analysis
  calculables: list[Calculable]
  approximate_absorption_spectrum: bool
  calculate_absorption_spectrum: bool
  extrapolate_induced_dipole: dict | None = None
  
  # Output and logging
  log_level: str
  save: bool
  frames_interval: int | None = None
  cubefile_generator: CubefileGenerator | None = None
  run_id: str
  
  def __init__(
    self,
    molecule: str,
    basis: str = "sto-3g",
    dt: float = 0.01,
    timeframe: float = 150.0,
    propagation_method: str = "rk4",
    pulses: list[Pulse] = Pulse.GAUSSIAN_DEFAULTS(axis=[1, 1, 1]),
    calculables: list[Calculable] = [
        Calculable.INDUCED_DIPOLE_DEFAULT(axis="x"),
        Calculable.INDUCED_DIPOLE_DEFAULT(axis="y"),
        Calculable.INDUCED_DIPOLE_DEFAULT(axis="z"),
    ],
    approximate_absorption_spectrum: bool = True,
    calculate_absorption_spectrum: bool = False,
    save: bool = True,
    frames_interval: int | None = 25
  ) -> "SimulationConfig":
    """
    Create a simulation configuration.
    
    Args:
        molecule (str): Molecule geometry string (XYZ format or atom positions)
        basis (str): Basis set name
        dt (float): Time step size
        timeframe (float): Total simulation time
        propagation_method (str): Integration method
        log_level (str): Logging level
        pulses (list[Pulse]): List of external field pulses
        calculables (list[Calculable]): List of observables to calculate
        approximate_absorption_spectrum (bool): Calculate approximate spectrum (1 simulation sub-run)
        calculate_absorption_spectrum (bool): Calculate full spectrum (3 simulation sub-runs)
        extrapolate_induced_dipole (dict | None): Extrapolation settings
        save (bool): Save cube files, f.e. for visualization
        frames_interval (int | None): simulation-step interval for cube file frames
        cubefile_generator (CubefileGenerator | None): Cube file generator instance
        run_id (str): Unique simulation run identifier (auto-generated)
    """
    self.molecule = molecule
    self.basis = basis
    self.dt = dt
    self.timeframe = timeframe
    self.propagation_method = propagation_method
    self.log_level = "INFO"
    self.pulses = pulses if pulses is not None else []
    self.calculables = calculables if calculables is not None else []
    self.approximate_absorption_spectrum = approximate_absorption_spectrum
    self.calculate_absorption_spectrum = calculate_absorption_spectrum
    self.extrapolate_induced_dipole = None
    self.save = save
    self.frames_interval = frames_interval
    self.run_id = self._generate_run_id()
    if save:
      filename = f"density_diff"
      self.cubefile_generator = CubefileGenerator(outfile=filename, run_id=self.run_id)
    
    # Set propagation type based on method
    propagation_types = {
      "forward_euler": "rk",
      "explicit_midpoint": "rK",
      "heun": "rk",
      "rk4": "rk",
      "euler_heun": "adaptive_rk",
      "fehlberg": "adaptive_rk",
      "magnus": "magnus"
    }
    self.propagation_type = propagation_types.get(self.propagation_method)
  
  def validate(self) -> "SimulationConfig":
    """
    Validates configuration using Pydantic schema, but doesn't resolve any new defaults or value-changes.
    
    This uses the same validation rules as YAML input configs.
    Raises ValidationError if configuration is invalid.
    
    Returns:
        self for method chaining
        
    Example:
        config = SimulationConfig.create(molecule="H 0 0 0", basis="sto-3g")
        config.validate()  # Will raise ValidationError if invalid
    """
    
    # Build a dict in the format expected by InputConfigModel
    config_dict = self.to_dict()
    
    for calculable in config_dict["analysis"]["observables"].values():
    # avoid triggering "calculation_mode is computed internally; do not set it"
      if "calculation_mode" in calculable:
        del calculable["calculation_mode"]
    # name is called type in the schema
      calculable["type"] = calculable.pop("name")
    
    # Validate using Pydantic (will raise ValidationError if invalid)
    InputConfigModel.model_validate(config_dict)
    return self
  
  @classmethod
  def create(
    cls,
    molecule: str,
    basis: str = "sto-3g",
    dt: float = 0.01,
    timeframe: float = 150.0
  ) -> "SimulationConfig":
    """
    Simplified factory method exposing only core parameters.
    
    Creates a SimulationConfig with sensible defaults for everything else.
    
    Args:
        molecule: Molecule geometry string (XYZ format or atom positions)
        basis: Basis set name (default: "sto-3g")
        dt: Time step size (default: 0.01)
        timeframe: Total simulation time (default: 150.0)

    Returns:
        SimulationConfig
        
    Example:
        from tdhf import tdhf, SimulationConfig
        
        config = SimulationConfig.create(
            molecule="H2",
            basis="sto-3g",
            dt=0.01,
            timeframe=150.0,
        )
        results = tdhf(config)
    """
    
    propagation_method = "rk4"
    pulses = Pulse.GAUSSIAN_DEFAULTS(axis=[1, 1, 1])
    calculables = [
        Calculable.INDUCED_DIPOLE_DEFAULT(axis="x"),
        Calculable.INDUCED_DIPOLE_DEFAULT(axis="y"),
        Calculable.INDUCED_DIPOLE_DEFAULT(axis="z"),
    ]
    approximate_absorption_spectrum = True
    save = True
    frames_interval = 25
    
    config = cls(
      molecule=molecule,
      basis=basis,
      dt=dt,
      timeframe=timeframe,
      propagation_method=propagation_method,
      pulses=pulses,
      calculables=calculables,
      approximate_absorption_spectrum=approximate_absorption_spectrum,
      save=save,
      frames_interval=frames_interval,
    )
    
    return config
  
  @classmethod
  def from_dict(cls, config_dict: dict) -> "SimulationConfig":
    """
    Create a SimulationConfig from a dictionary.
    
    Args:
        config_dict: Dictionary containing configuration parameters
        
    Returns:
        SimulationConfig instance
        
    Example:
        config = SimulationConfig.from_dict({
            "molecule": "H 0 0 0; H 0 0 0.74",
            "basis": "sto-3g",
            "dt": 0.01,
            "timeframe": 10.0
        })
    """
    return cls(**config_dict)
  
  @staticmethod
  def from_experimental_attributes(
    self,
    *,
    molecule: str,
    basis: str = "sto-3g",
    dt: float = 0.01,
    timeframe: float = 150.0,
    propagation_method: str = "rk4",
    log_level: str = "INFO",
    pulses: list[Pulse] | None = default_pulses,
    calculables: list[Calculable] | None = None,
    approximate_absorption_spectrum: bool = True,
    calculate_absorption_spectrum: bool = False,
    extrapolate_induced_dipole: dict | None = None,
    save: bool = False,
    frames_interval: int | None = None,
    # cubefile_generator: CubefileGenerator | None = None,
    # run_id: str | None = None,
  ):
    """
    Experimental method for creating SimulationConfig with all attributes as keyword arguments.
        
    Returns:
        SimulationConfig instance
    """
    return SimulationConfig(
      molecule=molecule,
      basis=basis,
      dt=dt,
      timeframe=timeframe,
      propagation_method=propagation_method,
      log_level=log_level,
      pulses=pulses if pulses is not None else [],
      calculables=calculables if calculables is not None else [],
      approximate_absorption_spectrum=approximate_absorption_spectrum,
      calculate_absorption_spectrum=calculate_absorption_spectrum,
      extrapolate_induced_dipole=extrapolate_induced_dipole,
      save=save,
      frames_interval=frames_interval,
    )
  
  @staticmethod
  def _generate_run_id() -> str:
    """Generate a unique run ID based on timestamp."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
  
  def to_dict(self) -> dict:
    """
    Convert configuration to dictionary.
    
    Returns:
        Dictionary representation of the configuration
    """
    config_dict = config_dict = {
      "simulation": {"method": "hf", "log_level": self.log_level},
      "system": {"molecule": self.molecule, "basis": self.basis},
      "time": {"dt": self.dt, "timeframe": self.timeframe},
      "propagation": {"method": self.propagation_method},
      "laser": {"pulses": {"gaussian_pulses": {p.user_name: {
          "intensity": p.intensity,
          "center": p.center,
          "timing": p.timing,
          "standard_deviation": p.standard_dev,
          "axis": [1 if p.axis == ax else 0 for ax in ["x", "y", "z"]],
        } for p in self.pulses}}},
      "analysis": {
        "observables": {c.user_name: {
            "name": c.name,
            "calculation_mode": c.calculation_mode,
            "calculation_delays": c.calculation_delays,
            "calculation_intervals": c.calculation_intervals,
            "calculation_times": c.calculation_times,
          } for c in self.calculables},
        "approximate_absorption_spectrum": self.approximate_absorption_spectrum,
        "calculate_absorption_spectrum": self.calculate_absorption_spectrum,
        "extrapolate_induced_dipole": {
          "steps_beyond_timeframe": self.extrapolate_induced_dipole["steps_beyond_timeframe"] if self.extrapolate_induced_dipole else None,
          "enabled": self.extrapolate_induced_dipole["enabled"] if self.extrapolate_induced_dipole else None
        }
      },
      "cubefile": {"save": self.save, "frames_interval": self.frames_interval},
    }
    
    return config_dict