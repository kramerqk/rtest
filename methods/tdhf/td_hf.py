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


#TODO dont use sys path hack
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[2]))
from modules import propagators                # import the module
from settings import Cfg

# from TDHF_Proto.modules import propagators
# from TDHF_Proto.methods.tdhf import tdhf_config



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

# td_hf_simulation(settings=lib.Settings(dt=0.01,))

class Operator:
  def __init__(self, mo_matrix=None, ao_matrix=None):
    if mo_matrix is None and ao_matrix is None:
      raise ValueError("Either mo_matrix or ao_matrix must be provided.")
    self.mo_matrix = mo_matrix
    self.ao_matrix = ao_matrix

class DipoleOperator(Operator):
  """ Operator that also has an init value attribute
  """
  def __init__(self, mo_matrix=None, ao_matrix=None, init_value=None):
    super().__init__(mo_matrix=mo_matrix, ao_matrix=ao_matrix)
    self.init_value = init_value

# DEF FOCK-DM COMMUTATOR FUNCTION

def dm_differential_eq_from_EOM(t, dm, hcore, eri_mo, dipole_operator, laser_pulses):
  
  # CALCULATE FOCK FROM CURRENT (at time t) DM
  
  # add hcore (depends on basis functions only)
  fock = np.array(hcore,dtype='complex') # TODO make global so reuse memory
  # add Coulomb term
  fock += np.einsum('pqrs,pq->rs',eri_mo, dm)
  # add Exchange term
  fock -= 0.5 * np.einsum('prqs,pq->rs',eri_mo, dm)
  # add Laser interaction 
  # (add dipole operator matrix, because H with electric field is 
  # H_old + E(t)*mu which, when expressed in basis form, is 
  # F = H_old_matrix - E(t)*mu_matrix)
  
  # CALC LASER FIELD INTENSITY AT TIME T
  total_laser_E_x = 0.0
  total_laser_E_y = 0.0
  total_laser_E_z = 0.0
  for pulse in laser_pulses:
    match pulse.axis:
      case "x":
        total_laser_E_x += pulse.get_laserpulse(t)
      case "y":
        total_laser_E_y += pulse.get_laserpulse(t)
      case "z":
        total_laser_E_z += pulse.get_laserpulse(t)
  
  fock += -1.0 * total_laser_E_x * dipole_operator.mo_matrix[0, :, :]  # interaction along x-axis
  fock += -1.0 * total_laser_E_y * dipole_operator.mo_matrix[1, :, :]  # interaction along y-axis
  fock += -1.0 * total_laser_E_z * dipole_operator.mo_matrix[2, :, :]  # interaction along z-axis
    

  # CALCULATE FOCK DM COMMUTATOR
  
  commutator = fock @ dm - dm @ fock
  
  # CALCULATE TIME DERIVATIVE OF DM
  
  dm_dt = -1.0j * commutator

  return dm_dt


def td_hf_simulation(cfg: Cfg):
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

  # CALCULATE DM0 USING RHF
  
  mean_field = scf.RHF(mol)
  mean_field.verbose = 5
  mean_field.kernel()  # calculate orbitals using Restricted Hartree-Fock (time independant)

  dm0 = np.diag(
    mean_field.mo_occ
  )  # NOTE: Create density matrix (Diagonal) <-- from Orbital Occupancy (1D array)

  # INIT DM

  dm = np.array(dm0, dtype="complex")

  n_mo = mean_field.mo_coeff.shape[1]

  # CONVERT ERIs and HCORE AO TO MO BASIS
  
  eri_mo = ao2mo.incore.full(mean_field._eri, mean_field.mo_coeff)
  eri_mo = ao2mo.restore(1, eri_mo, n_mo)  # shape (nmo, nmo, nmo, nmo)

  hcore = mean_field.get_hcore()
  hcore = np.einsum('ab,ap,bq->pq',hcore,eris.mo_coeff,eris.mo_coeff,optimize='optimal')
  
  # CALCULATE

  # PREPARE OPERATORS FOR OBSERVABLES IN MO BASIS
  
  # for observable in cfg.observables:
  #   match observable.name:
  #     case "induced_dipole":
  _dipole_operator_ao = mol.intor("int1e_r")  # (3, nao, nao)
  _dipole_operator_mo = np.einsum('xab,ap,bq->xpq', _dipole_operator_ao, mean_field.mo_coeff, mean_field.mo_coeff, optimize="optimal")
  _initial_dipole_value_z = -1.0 * np.einsum("ij,ij->", _dipole_operator_mo[2, :, :], dm0)
  dipole_operator = DipoleOperator(mo_matrix=_dipole_operator_mo, init_value=_initial_dipole_value_z)

  # DEF TIME ARRAY

  time = np.arange(0.0, cfg.time_frame, cfg.dt)

  observable_values = []
  
  

  # TIME LOOP
  
  for t in time:
    
    # PROPAGATE DM
    
    dm = propagators.runge_kutta_4(
      t=t, 
      y=dm, 
      dt=cfg.dt, 
      func=dm_differential_eq_from_EOM, 
      kwargs={
        "hcore": hcore,
        "eri_mo": eri_mo,
        "dipole_operator": dipole_operator,
        "laser_pulses": cfg.laser_pulses,
      }
    )
  
  # for t in time:
  #   # CALC LASER FIELD AT TIME T
  #   total_field = 0.0
  #   for pulse in settings.laser_pulses:
  #     total_field += pulse.get_laserpulse(t)
    
  #   # CALC HARTREE-FOCK FOCK MATRIX
  #   fock_mo = mean_field.get_fock(dm=dm)
    
  #   # ADD LASER INTERACTION TERM
  #   fock_mo -= total_field * dip_operator_mo[2, :, :]  # interaction along z-axis

  #   # TIME PROPAGATE DM USING RK4
  #   def liouville_von_neumann(t, dm):
  #     commutator = fock_mo @ dm - dm @ fock_mo
  #     return -1.0j * commutator
  #def function(rt,t,y):
  #  fock = rt.construc_fockmatrix(dm=y,t=t)
  #  commutator  = -1.0j * fock@y
  #  commutator -= -1.0j * y@fock
  #  return commutator


