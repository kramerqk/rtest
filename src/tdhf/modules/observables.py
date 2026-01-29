import numpy as np


def induced_dipole(dipole_operator, dm):
  """
  Calculate the induced dipole moment along the laser polarization direction (z-axis)
  """
  value = -1.0 * np.einsum("ij,ij->", dipole_operator[2, :, :], dm)
  return value
