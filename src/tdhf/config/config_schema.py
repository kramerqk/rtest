#########################################################################################################################
# This file defines the configuration schema of the <input.yaml> or <input.template.yaml> for validation with pydantic. #
#########################################################################################################################

# quick explanation of pydantic:
#
# TLDR:
#   - We define classes for each section/subsection of the yaml input
#       - Each class defines the fields (parameters) in that section/subsection
#       - We can provide default values for fields, or make them optional
#       - We can define validator-methods in these classes to enforce constraints 
#           on the values of fields in these sections
#   - InputConfigModel is the top-level config class, which contains all sections as fields
# 
# 
# MORE IN DEPTH:
# 
# Pydantic loads the yaml into the InputConfigModel.
#
# It calls the validators in each class, as it fills them with the fields from the yaml.
# 
# @field_validator is called for a single field after it is set.
# These methods use @classmethod because the class is not yet fully constructed at
# time of validation, so there is no self.
# 
# @model_validator is called for the whole class after all fields are set.
# These methods are not class methods but instance methods and can use self,
# because the class is fully constructed at the point of validation.
# 
# Within each class, we can...
#   - Require one of several values for a field using Literal[val_a, val_b, ...]
#   - Provide default values for fields using field_name: type = default_value
#   - Make fields optional using Optional[type] (which makes the field default to None if not provided)
#   - Use validators to enforce constraints on the values of fields
#       - field_validator for single fields 
#           (must return the final field value) 
#       - model_validator for cross-field validation (f.e., ensuring exactly one of two fields is set)
#           (must return the final model instance, usually self afaik)
#       - both validators can raise ValueError to indicate invalid input, 
#           or use warnings.warn to issue warnings
#
# Additional Note:
#   - We use model_validator(mode="after") for validation after all fields are set by pydantic.
#       model_validator(mode="before") gets the raw input mapping (a dict) that came from the
#       YAML/JSON loader. It contains only the keys the user provided (nested blocks appear as plain dicts).
#       Defaults, type coercion and constructed nested models are not applied yet.

from __future__ import annotations

# GPT Explanation of __future__.annotations:
# It tells Python to store type annotations as strings instead of evaluating them immediately.
# This enables forward references (f.e., referring to a class before it is defined) 
# and reduces runtime overhead from evaluating annotations.

from importlib.resources import files
import tdhf.definitions

from typing import List, Optional, Literal, Dict, Set

import warnings
from pydantic import BaseModel, Field, field_validator, model_validator
import yaml

import logging
# get logger
logger = logging.getLogger("tdhf.config.schema")


# ---------- SIMULATION ----------

class SimulationConfig(BaseModel):
    # Required, one of "hf", "dft", or "dft_not_von_neumann"
    method: Literal["hf", "dft", "dft_not_von_neumann"]

    # Log level for simulation output
    # WARNING: Only errors and warnings
    # INFO: Standard output with key information
    # VERBOSE: Detailed output including timestep progress
    # DEBUG: Full debugging information
    log_level: Literal["WARNING", "INFO", "VERBOSE", "DEBUG"] = "INFO"

# ---------- SYSTEM ----------

class SystemConfig(BaseModel):
    # Either reference_molecule or molecule must be provided
    reference_molecule: Optional[str] = None
    molecule: Optional[str] = None

    # Basis can default to "sto-3g"
    basis: str = "sto-3g"

    @model_validator(mode="after")
    def check_reference_xor_molecule(self):
        """
        Exactly one of reference_molecule or molecule must be provided.
        - If both are None or both are set -> error.
        """
        ref_set = bool(self.reference_molecule)
        mol_set = bool(self.molecule)

        if ref_set == mol_set:
            # both True or both False
            raise ValueError(
                "Exactly one of 'reference_molecule' or 'molecule' must be provided "
                "(can't be neither or both)."
            )
        

        return self


# ---------- TIME ----------

class TimeConfig(BaseModel):
    dt: float
    timeframe: float

    @field_validator("dt")
    @classmethod
    def check_dt_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("time.dt must be > 0") # TODO could consider allowing negative dt, and starting the simulation at the end time 
        return v

    @field_validator("timeframe")
    @classmethod
    def check_timeframe_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("time.timeframe must be > 0")
        return v


# ---------- OBSERVABLES ----------

class ObservableConfig(BaseModel):
    # Allowed types
    type: Literal[
        "induced_dipole_x", 
        "induced_dipole_y", 
        "induced_dipole_z", 
        "magnetic_moment",
        ]

    # Default to 1 if not given
    calculation_intervals: list[tuple[float, float]] | tuple[float, float] | None = None
    calculation_delays: list[float] | float | None = None
    calculation_times: list[float] | None = None

    calculation_mode: Literal["all", "defined_times"] | None = None

    @model_validator(mode="before")
    def forbid_user_calculation_mode(cls, values):
        if "calculation_mode" in values:
            raise ValueError("observables.*.calculation_mode is computed internally; do not set it.")
        return values

    @field_validator("calculation_delays")
    @classmethod
    def check_delays(cls, delays: list[float] | float | None) -> list[float] | float:
        if delays is None:
            return delays
        if isinstance(delays, list):
            for i, delay in enumerate(delays):
                if delay is None:
                    delays[i] = 0.0
                if delay < 0:
                    raise ValueError("observables.*.calculation_delays must be float >= 0 or list of floats >= 0")
        else:
            if delays < 0:
                raise ValueError("observables.*.calculation_delays must be float >= 0 or list of floats >= 0")
        return delays
    
    @field_validator("calculation_intervals")
    @classmethod
    def check_intervals(cls, intervals: list[tuple[float, float]] | tuple[float, float] | None) -> list[tuple[float, float]] | None:
        if intervals is None:
            return intervals
        if isinstance(intervals, tuple):
            intervals = [intervals]
        for interval in intervals:
            if len(interval) != 2:
                raise ValueError("Each observables.*.calculation_intervals entry must be a tuple of (start_time, end_time)")
            if interval[0] >= interval[1]:
                raise ValueError("In observables.*.calculation_intervals, start_time must be less than end_time")
        return intervals
    
    @model_validator(mode="after")
    def set_calculation_mode(self):
        """
        At least one of calculation_times, calculation_intervals, or calculation_delays must be provided.
        If none are provided, default calculation_delays to 0.0 (calculate at all times).
        """
        if (self.calculation_intervals is None) and (self.calculation_delays is not None):
            raise ValueError("observables.*.calculation_intervals must be provided if calculation_delays is provided. If you wish to calculate at all times, all calculation-time-options.")
        if (
            self.calculation_times is None
            and self.calculation_intervals is None
            and self.calculation_delays is None
        ):
            self.calculation_mode = "all"
        else:
            self.calculation_mode = "defined_times"
        return self

class ExtrapolateInducedDipoleConfig(BaseModel):
    steps_beyond_timeframe: int | None = None
    enabled: bool = False

    @field_validator("steps_beyond_timeframe")
    @classmethod
    def check_steps_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("extrapolate_induced_dipole.steps_beyond_timeframe must be > 0")
        return v
    
    # validate that if enabled is True, steps_beyond_timeframe must be provided
    @model_validator(mode="after")
    def check_enabled_and_steps(cls, self):
        if self.enabled and self.steps_beyond_timeframe is None:
            raise ValueError("extrapolate_induced_dipole.steps_beyond_timeframe must be provided when extrapolate_induced_dipole.enabled is True")
        return self


class AnalysisConfig(BaseModel):
    approximate_absorption_spectrum: Optional[bool] = None
    calculate_absorption_spectrum: Optional[bool] = None
    observables: Dict[str, ObservableConfig] = Field(default_factory=dict)
    extrapolate_induced_dipole: Optional[ExtrapolateInducedDipoleConfig] = None

    @field_validator("observables", mode="before")
    @classmethod
    def coerce_none_to_empty_dict(cls, v):
        """Treat explicit null as if the key was omitted."""
        if v is None:
            return {}
        return v

    @model_validator(mode="after")
    def check_absorption_spectrum_mutual_exclusivity(self):
        """
        Ensure that both approximate_absorption_spectrum and calculate_absorption_spectrum
        cannot be True at the same time.
        """
        if (self.approximate_absorption_spectrum is True and 
            self.calculate_absorption_spectrum is True):
            raise ValueError(
                "Both 'approximate_absorption_spectrum' and 'calculate_absorption_spectrum' "
                "cannot be True at the same time. Choose one or the other."
            )
        return self

# ---------- PROPAGATION ----------

class PropagationConfig(BaseModel):
    # Allowed fixed methods + "custom_<name>"
    method: str = "rk4"

    @field_validator("method")
    @classmethod
    def check_method(cls, v: str) -> str:
        allowed_fixed = {
            "forward_euler",
            "explicit_midpoint",
            "heun",
            "rk4",
            "euler_heun",
            "fehlberg",
            "magnus",
        }
        if v in allowed_fixed:
            return v
        if v.startswith("custom_"):
            return v
        raise ValueError(
            "propagation.method must be one of "
            f"{sorted(allowed_fixed)} or start with 'custom_'. Got: {v!r}"
        )


# ---------- CUBEFILE ----------

class CubeFileConfig(BaseModel):
    # Required: save (bool-ish)
    save: bool

    # Only required if save is True
    frames_interval: Optional[int] = None

    cutoff: float = 0.001
    filename: str = "density_diff"

    @model_validator(mode="after")
    def check_frames_if_save(self):
        """
        If save is True, frames_interval must be provided.
        """
        if self.save and self.frames_interval is None:
            raise ValueError(
                "cubefile.frames_interval must be provided when cubefile.save is True"
            )
        return self


# ---------- LASER  ----------

class GaussianLaserPulse(BaseModel):
    """
    One Gaussian laser pulse.

    Required:
      - timing
      - axis

    Defaults (from your template):
      - intensity: 2e-5
      - center: 0.0
      - standard_deviation: 0.2
    """
    intensity: float = 2e-5
    center: float = 0.0
    standard_deviation: float = 0.2

    timing: float
    # axis must be list of length 3 with floats
    axis: List[float]
    # axis: str  # you could restrict to Literal["x", "y", "z"] if you want

    @field_validator("axis")
    @classmethod
    def check_axis_length(cls, v: List[float]) -> List[float]:
        if len(v) != 3:
            raise ValueError("laser.pulses.*.axis must be a list of three floats")
        return v


# We will model pulses-subsections as dicts:
# gaussian_laser_pulses:
#   pulse_1: { ... }
#   pulse_2: { ... }
#   ...
# => Dict[str, GaussianLaserPulse]

class PulsesConfig(BaseModel):
    """Optional subsections for different pulse types."""
    # Each pulse type is optional
    gaussian_pulses: Dict[str, GaussianLaserPulse] = Field(default_factory=dict)
    # TODO what would happen if multiple pulses are defined with same name?
    # TODO possibly add other pulse types and/or options later
    
    @field_validator("gaussian_pulses", mode="before")
    @classmethod
    def coerce_none_to_missing(cls, v):
        """Treat explicit 'null' as if the key was omitted."""
        if v is None:
            return {}
        return v
    
    # Warning if no pulses are defined
    @model_validator(mode="after")
    def check_at_least_one_pulse(self):
        total_pulses = sum(
            len(pulse_dict)
            for pulse_dict in [
                self.gaussian_pulses,
                # TODO add other pulse types here when implemented
            ]
        )
        if total_pulses == 0:
            warnings.warn(
                "No pulses defined in 'laser' section. "
                "Simulation will run without external field.",
                UserWarning,
            )
        return self

class LaserConfig(BaseModel):
    # pulses-subsection can contain subsections such as gaussian_pulses, etc.
    pulses: PulsesConfig = Field(default_factory=PulsesConfig)


# ---------- TOP-LEVEL CONFIG ----------

class InputConfigModel(BaseModel):
    
    # required sections
    simulation: SimulationConfig
    system: SystemConfig
    time: TimeConfig
    cubefile: CubeFileConfig
    
    # not required sections
    laser: LaserConfig = Field(default_factory=LaserConfig)
    # observables: Dict[str, ObservableConfig] = Field(default_factory=dict)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    propagation: PropagationConfig = Field(default_factory=PropagationConfig)

    # validation across sections
    @model_validator(mode="after")
    def check_observables_and_reference_molecule(self):
        
        # Warning if approximate_absorption_spectrum is True but no pulses are defined
        if self.analysis.approximate_absorption_spectrum is True:
            total_pulses = sum(
                len(pulse_dict)
                for pulse_dict in [
                    self.laser.pulses.gaussian_pulses,
                    # TODO add other pulse types here when implemented
                ]
            )
            if total_pulses == 0:
                warnings.warn(
                    "analysis.approximate_absorption_spectrum is True but no laser pulses are defined. ",
                    UserWarning,
                )
        
        # Warning if calculate_absorption_spectrum is True but no pulses are defined
        if self.analysis.calculate_absorption_spectrum is True:
            total_pulses = sum(
                len(pulse_dict)
                for pulse_dict in [
                    self.laser.pulses.gaussian_pulses,
                    # TODO add other pulse types here when implemented
                ]
            )
            if total_pulses == 0:
                warnings.warn(
                    "analysis.calculate_absorption_spectrum is True but no laser pulses are defined. ",
                    UserWarning,
                )
            # warning if any other calculables are defined (they will be ignored)
            if len(self.analysis.observables) > 0:
                warnings.warn(
                    "analysis.calculate_absorption_spectrum is True, so other observables will be ignored.",
                    UserWarning,
                )
        
        # Resolve default for approximate_absorption_spectrum
        if self.analysis.approximate_absorption_spectrum is None:
            # Check if any pulses are defined
            total_pulses = sum(
                len(pulse_dict)
                for pulse_dict in [
                    self.laser.pulses.gaussian_pulses,
                    # TODO add other pulse types here when implemented
                ]
            )
            self.analysis.approximate_absorption_spectrum = (total_pulses > 0)

        # Ensure observables have unique 'type' (no duplicates)
        seen_types: dict[str, str] = {}
        for name, obs in self.analysis.observables.items():
            if obs.type in seen_types:
                first = seen_types[obs.type]
                raise ValueError(
                    f"Duplicate observable type {obs.type!r} in observables "
                    f"(first occurrence: {first}, duplicate: {name}). "
                    f"Each type may only appear once."
                )
            seen_types[obs.type] = name
        
        # Check if reference_molecule exists in reference_molecules.yaml (if given)
        # This is done here because it requires loading an external file
        if self.system.reference_molecule is not None:
            yaml_filename = 'reference_molecules.yaml'
            reference_molecules_yaml = files(tdhf.definitions).joinpath(yaml_filename)
            
            with reference_molecules_yaml.open('r') as f:
                reference_molecules = yaml.safe_load(f)
            if self.system.reference_molecule not in reference_molecules:
                raise ValueError(
                    f"No default coordinates for reference molecule '{self.system.reference_molecule}' "
                    f"found in '{tdhf.definitions.__name__}/{yaml_filename}'. "
                    f"Available molecules: {list(reference_molecules.keys())}"
                )

        # warning if calculation times/intervals lie outside of timeframe
        timeframe = self.time.timeframe
        for name, obs in self.analysis.observables.items():
            if obs.calculation_times is not None:
                for t in obs.calculation_times:
                    if not (0.0 <= t <= timeframe):
                        warnings.warn(
                            f"Observable '{name}' has calculation_time {t} outside of simulation timeframe [0.0, {timeframe}].",
                            UserWarning,
                        )
            if obs.calculation_intervals is not None:
                for start, end in obs.calculation_intervals:
                    if start < 0.0 or end > timeframe:
                        warnings.warn(
                            f"Observable '{name}' has calculation_interval ({start}, {end}) extending outside of simulation timeframe [0.0, {timeframe}].",
                            UserWarning,
                        )

        return self
