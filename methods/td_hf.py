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


# import lib

# my_settings = td_hf.SettingClasses.Settings(
#   dt=0.01,
#   observables=[
#     td_hf.SettingClasses.Observable(
#       name="induced_dipole",
#       time_between_calculations=td_hf.Operator(ao_matrix=np.eye(2)),
#     )
#   ]
# )

td_hf_simulation(settings=lib.Settings(dt=0.01,))

class Operator:
  def __init__(self, mo_matrix=None, ao_matrix=None):
    if mo_matrix is None and ao_matrix is None:
      raise ValueError("Either mo_matrix or ao_matrix must be provided.")
    self.mo_matrix = mo_matrix
    self.ao_matrix = ao_matrix

class Pulse:
  def __init__(self, intensity=2e-5, standard_dev=0.2, center=0.0, timing=0.0):
    self.intensity = intensity
    self.standard_dev = standard_dev
    self.center = center
    self.timing = timing

  def get_laserpulse(self, time):
    pulse = self.intensity * np.exp(-0.5 * (time - self.center) ** 2 / self.standard_dev**2)
    return pulse

DEFAULT_PULSE = Pulse()

class ObservableSettings:
  def __init__(self, time_between_calculations: Operator, name: str):
    self.time_between_calculations = time_between_calculations
    self.name = name

class Settings:
  def __init__(self, dt=0.01, time_frame=500, laser_pulses: list[Pulse]=[DEFAULT_PULSE], observables=[]):
    self.dt = dt
    self.time_frame = time_frame
    self.laser_pulses = laser_pulses
    self.observables = observables

def td_hf_simulation(dt=0.01, time_frame=500, laser_pulses: list[Pulse]=[DEFAULT_PULSE], observables):
  """ Time-Dependent Hartree-Fock Simulation for H2 molecule under a Gaussian laser pulse
  Args:
    dt (float): time step in atomic units
    time_frame (int): number of time steps
  Returns:
  """
  # DEFINE MOLECULE
  
  mol = gto.Mole()  # NOTE: Gaussian Type Orbitals
  mol.verbose = 5
  mol.atom = "H 0.0 0.0 0.0; H 0.0 0.0 1.0"
  mol.basis = "sto-3g"  # basis s
  mol.build()  # build molecular orbital basis

  # CALCULATE INIT DM USING RHF
  
  mean_field = scf.RHF(mol)
  mean_field.verbose = 5
  mean_field.kernel()  # calculate orbitals using Restricted Hartree-Fock (time independant)

  dm0 = np.diag(
    mean_field.mo_occ
  )  # NOTE: Create density matrix (Diagonal) <-- from Orbital Occupancy (1D array)


  n_mo = mean_field.mo_coeff.shape[1]

  # CONVERT ERIs AO TO MO BASIS
  
  eri_mo = ao2mo.incore.full(mean_field._eri, mean_field.mo_coeff)
  eri_mo = ao2mo.restore(1, eri_mo, n_mo)  # shape (nmo, nmo, nmo, nmo)

  # CONVERT DIPOLE OPERATOR AO TO MO BASIS
  
  
  
  dipole_operator_ao = mol.intor("int1e_r")  # (3, nao, nao)
  dip_operator_mo = np.einsum('xab,ap,bq->xpq', dipole_operator_ao, mean_field.mo_coeff, mean_field.mo_coeff, optimize="optimal")
  
  dm = np.array(dm0, dtype="complex")
  time = np.arange(0.0, time_frame, dt)
  
  # MAKE DM COMPLEX
  
  dm = np.array(dm0, dtype="complex")
  
  # DEF TIME ARRAY
  
  time = np.arange(0.0, tf, dt)
  
  # DEF INDUCED DIPOLE MOMENT
  
  
  
  
  
  
  # TIME LOOP add pulse timing
  
  
  