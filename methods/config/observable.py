from typing import Literal
import numpy as np


class ObservableCfg:
  def __init__(
    self, 
    user_name: str,
    calculation_interval: int,
    observable_type: str,
    save_axis_explicit: bool = False,
    axis_range: tuple[float, float] | None = None,
    axis_units: str | None = None,
    axis_label: str | None = None,
  ):
    # TODO: change the list of allowed observables to yaml
    self.user_name = user_name
    self.observable_type = observable_type
    self.calculation_interval = calculation_interval
    self.save_axis_explicit = save_axis_explicit
    self.axis_range = axis_range
    if (axis_range is None) and (save_axis_explicit is False):
      raise ValueError("If 'save_axis_explicit' is False, 'axis_range' must be provided, and vice versa.")
    self.axis_units = axis_units
    self.axis_label = axis_label

class ObservableData:
  cfg: ObservableCfg
  values: list
  axis_explicit: list | None
  axis_range: tuple[float, float] | None
  axis_mode: Literal["explicit", "range"]
  axis_units: str | None
  axis_label: str | None
  
  def __init__(self, cfg: ObservableCfg):
    self.cfg: ObservableCfg = cfg
    self.values: list = []
    if cfg.save_axis_explicit:
      self.axis_explicit: list = []
      self.axis_range = None
      self.axis_mode = "explicit"
    else:
      self.axis_explicit = None
      self.axis_range = cfg.axis_range
      self.axis_mode = "range"
    self.axis_units = cfg.axis_units
    self.axis_label = cfg.axis_label
  
  def add_data_point(self, value, axis_value=None):
    self.values.append(value)
    if self.axis_mode == "explicit":
      if axis_value is None:
        raise ValueError("Axis value must be provided when 'axis_mode' is 'explicit'.")
      self.axis_explicit.append(axis_value)