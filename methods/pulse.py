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


class Cfg:
  def __init__(
    self,
    dt=0.01,
    time_frame=500,
    laser_pulses: List[Pulse] = [DEFAULT_PULSE],
    observables: List[Observable] = [Observable(name="induced_dipole", dt_between_calculations=1)],
    atom="H 0.0 0.0 0.0; H 0.0 0.0 1.0",  # geometry of H2 molecule
    basis="sto-3g",  # basis set
  ):
    self.dt = dt
    self.time_frame = time_frame
    self.laser_pulses = laser_pulses
    self.observables = observables
    self.atom = atom
    self.basis = basis
