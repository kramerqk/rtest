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

#DFT MODULES
from pyscf import gto, scf, dft, tddft

import matplotlib.pyplot as plt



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

def build_fock_dft(dm_mo, t, mean_field, dipole_operator_ao, pulse):
  """ Build Fock matrix for DFT with time-dependent perturbation
  Args:
    dm: Density matrix
    t: time
  Returns:
    fock: Fock matrix
  """
  # convert density matrix (MO basis) to AO basis
  C = mean_field.mo_coeff
  dm_ao = C @ dm_mo @ C.T.conj()

  # Kohn-Sham Fock matrix construction in AO basis: Hcore + Coulomb + XC
  # pass a real-valued AO density to get_veff (numerical integrator expects real density)
  # Debug: ensure types/shapes are correct before calling PySCF internals
  try:
    _dbg = dict(mean_field_type=type(mean_field), dm_ao_type=type(dm_ao), dm_ao_shape=getattr(dm_ao, 'shape', None))
  except Exception:
    _dbg = {'mean_field_type': str(type(mean_field)), 'dm_ao_type': str(type(dm_ao))}
  # call get_veff and report a richer error if it fails
  # pass density as keyword to avoid it being interpreted as `mol`
  vxc = mean_field.get_veff(dm=dm_ao.real)
  
  F_ao = mean_field.get_hcore() + vxc

  # Add perturbation from laser pulse in AO basis (use AO dipole operator)
  F_ao += -pulse.get_laserpulse(t) * dipole_operator_ao[2]

  # Transform Fock back to MO basis so the propagation (which works in MO basis)
  # is consistent: F_mo = C^H * F_ao * C
  F_mo = C.T.conj() @ F_ao @ C
  return F_mo

def dm_time_derivative(dm, t, mean_field, dipole_operator_ao, pulse):
  """ Time derivative of density matrix
    Args:
        dm: Density matrix
        t: time
    Returns:
        d_dm_dt: Time derivative of density matrix
  """
  fock = build_fock_dft(dm, t, mean_field, dipole_operator_ao, pulse)
  commutator = -1.0j * (fock @ dm - dm @ fock)
  return commutator

def rk4_step(func, t, y, dt, *args):
  """ Perform a single RK4 step for density matrix propagation
    Args:
        t: current time
        dt: time step
        y: current density matrix
        func: function to compute time derivative
        args: additional arguments for func
    Returns:
        dm_next: Density matrix at next time step
  """
  k1 = func(y, t, *args)
  k2 = func(y + 0.5 * dt * k1, t + 0.5 * dt, *args)
  k3 = func(y + 0.5 * dt * k2, t + 0.5 * dt, *args)
  k4 = func(y + dt * k3, t + dt, *args)
  dm_next = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
  return dm_next


def td_dft_simulation(settings: Settings):
  """ Time-Dependent DFT Simulation for H2 molecule under a Gaussian laser pulse
  Args:
    settings (Settings): simulation settings
  Returns:
  """
  # DEFINE MOLECULE
  
  mol = gto.Mole()  # NOTE: Gaussian Type Orbitals
  mol.verbose = 5
  mol.atom = "H 0.0 0.0 0.0; H 0.0 0.0 1.0"
  mol.basis = "sto-3g"  # basis s
  mol.build()  # build molecular orbital basis

  # CALCULATE INIT DM USING RKS (Restricted Kohn-Sham)
  
  mean_field = dft.RKS(mol) 
  mean_field.xc = "lda,vwn" # Local Density Approximation with Vosko-Wilk-Nusair correlation
  mean_field.verbose = 5
  mean_field.kernel()  # calculate orbitals using Kohn-Sham (time independant)

  #Create initial density matrix in MO basis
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
  
  
  # MAKE DM COMPLEX
  
  dm = np.array(dm0, dtype="complex")
  
  # DEF TIME ARRAY
  
  time = np.arange(0.0, settings.time_frame, settings.dt)
  
  # DEF INDUCED DIPOLE MOMENT
  dipole = dip_operator_mo.copy()
  init_dipole = -1.0 * np.einsum('ij,ij->', dipole[2, :, :], dm)

  dipoles = []
  fields = []
  counter = 0
  dt = settings.dt



  #counting frames for cube files
  frame = 0
  #calculate initial density in AO basis
  dm0_ao = mean_field.mo_coeff @ dm0 @ mean_field.mo_coeff.T.conj()

  for t in time:
    # Propagate density matrix using RK4
    # pass AO dipole operator to the derivative/fock builder so the perturbation
    # is added in AO basis and the returned Fock is transformed to MO basis
    dm = rk4_step(dm_time_derivative, t, dm, dt, mean_field, dipole_operator_ao, settings.laser_pulses[0])

    # Calculate induced dipole moment
    induced_dipole = -1.0 * np.einsum('ij,ij->', dip_operator_mo[2], dm)
    dipoles.append(induced_dipole.real - init_dipole.real)  
    fields.append(settings.laser_pulses[0].get_laserpulse(t))
    # Convert density matrix to AO basis
    dm_ao = mean_field.mo_coeff @ dm @ mean_field.mo_coeff.T.conj()
    # Save cube file every N time steps (otherwise it's too many files)
    dm_ao_diff = (dm_ao - dm0_ao)*50
    #save cube diff
    if frame % 50 == 0:
        filename = f"density_frames/density_t{frame:05d}.cube"
        print(f"Writing cube file: {filename}")
        from pyscf.tools import cubegen
        cubegen.density(mean_field.mol, filename, dm_ao)
        cubegen.density(mean_field.mol, f"density_frames/diff_t{frame:05d}.cube", dm_ao_diff)
    frame += 1  
    counter += 1
  return time, dipoles, fields
  

# Example usage
settings = Settings(dt=0.01, time_frame=5)  # kleine Testzeit
time, dipoles, fields = td_dft_simulation(settings)

# Plot results
plt.figure(figsize=(10, 5))
plt.subplot(2, 1, 1)
plt.plot(time, dipoles, label='Induced Dipole Moment')
plt.xlabel('Time (a.u.)')
plt.ylabel('Dipole Moment (a.u.)')
plt.legend()
plt.subplot(2, 1, 2)
plt.plot(time, fields, label='Laser Field', color='orange')
plt.xlabel('Time (a.u.)')
plt.ylabel('Field Intensity (a.u.)')
plt.legend()
plt.tight_layout()
plt.show()
