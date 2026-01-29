from typing import Literal, List
import numpy as np


class Pulse:
  """
  Gaussian laser pulse.
  
  pulse(t) = intensity * exp( -0.5 * ((t - center) / standard_dev)**2 )

  :param intensity: Peak intensity of the laser pulse
  :type intensity: float
  :param standard_dev: Standard deviation of the pulse
  :type standard_dev: float
  :param center: Center in time of the laser pulse
  :type center: float
  :param timing: Timing of the pulse center
  :type timing: float
  :param axis: Polarization axis of the laser pulse ('x', 'y', or 'z')
  :type axis: str
  """
  def __init__(
    self,
    user_name: str = None,
    intensity=2e-5,
    standard_dev=0.2,
    center=0.0,
    timing=0.0,
    axis: Literal["x", "y", "z"] = "z",
  ):
    self.user_name = user_name
    self.intensity = intensity
    self.standard_dev = standard_dev
    self.center = center
    self.timing = timing
    self.axis = axis

  def get_laserpulse(self, time):
    """
    Get the intensity of the laser pulse along it's specified axis at time t.
    """
    pulse = self.intensity * np.exp(-0.5 * (time - self.center - self.timing) ** 2 / self.standard_dev**2)
    return pulse


DEFAULT_PULSE = Pulse()