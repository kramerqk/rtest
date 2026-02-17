import numpy as np

class Operator:
  def __init__(self, mo_matrix=None, ao_matrix=None):
    if mo_matrix is None and ao_matrix is None:
      raise ValueError("Either mo_matrix or ao_matrix must be provided.")
    self.mo_matrix = mo_matrix
    self.ao_matrix = ao_matrix

class DipoleOperator:
  """Operator that also has an init value attribute"""

  def __init__(self, operator: Operator, init_values: list[float] = None):
    self.operator = operator
    self.init_values = init_values

  def _calc_induced_dipole_along_axis(self, axis, dm) -> float:
    dipole_along_axis = -1.0 * np.einsum("ij,ij->", self.operator.mo_matrix[axis, :, :], np.real(dm)) # TODO why np.real?
    induced_dipole_along_axis = dipole_along_axis - self.init_values[axis]
    return induced_dipole_along_axis

  def get_decayed_induced_dipole_along_axis(self, axis, t, dm):

    # Apply exponential decay (lifespan of excited state)
    return self._calc_induced_dipole_along_axis(axis,dm) * np.exp(-1.0 * 0.04 * t)  


