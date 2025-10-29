#!/usr/bin/env python
import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf import ao2mo
from pyscf import dft
from pyscf.mp.mp2 import get_nocc, get_nmo

from pyscf import gto, scf, tddft
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

class Pulse:
  def __init__(self, intensity, standard_dev, center):
    self.intensity = intensity
    self.standard_dev = standard_dev
    self.center = center

  def get_laserpulse(self, time):
    pulse = self.intensity * np.exp(-0.5 * (time - self.center) ** 2 / self.standard_dev**2)
    return pulse

if __name__ == "__main__":
  #define molecule
  mol = gto.Mole()  # NOTE: Gaussian Type Orbitals
  mol.verbose = 5
  mol.atom = "H 0.0 0.0 0.0; H 0.0 0.0 1.0"
  mol.basis = "sto-3g"  # basis s
  mol.build()  # build molecular orbital basis

  #define pulse
  pulse = Pulse(intensity=2e-5, standard_dev=0.2, center=0.0)

  #calculate initial density matrix using RHF
  mf = scf.RHF(mol)
  mf.verbose = 5
  mf.kernel()  # calculate orbitals using Restricted Hartree-Fock (time independant)

  dm0 = np.diag(
    mf.mo_occ
  )  # NOTE: Create density matrix (Diagonal) <-- from Orbital Occupancy (1D array)
  

  