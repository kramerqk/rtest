from typing import Literal, List
import numpy as np


class Pulse:
  def __init__(
    self,
    intensity=2e-5,
    standard_dev=0.2,
    center=0.0,
    timing=0.0,
    axis: Literal["x", "y", "z"] = "z",
  ):
    self.intensity = intensity
    self.standard_dev = standard_dev
    self.center = center
    self.timing = timing
    self.axis = axis

  def get_laserpulse(self, time):
    pulse = self.intensity * np.exp(-0.5 * (time - self.center) ** 2 / self.standard_dev**2)
    return pulse


DEFAULT_PULSE = Pulse()