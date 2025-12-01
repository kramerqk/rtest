#!/usr/bin/env python
import numpy as np


from pyscf import ao2mo
from pyscf import dft
from pyscf import gto

from modules import propagators
from output.cubefile_generator import CubefileGenerator


class Operator:
  """Base operator class for storing operator matrices in AO and MO basis"""
  def __init__(self, mo_matrix=None, ao_matrix=None):
    if mo_matrix is None and ao_matrix is None:
      raise ValueError("Either mo_matrix or ao_matrix must be provided.")
    self.mo_matrix = mo_matrix
    self.ao_matrix = ao_matrix


class DipoleOperator(Operator):
  """Dipole operator that also stores initial value for calculating induced dipole"""
  def __init__(self, mo_matrix=None, ao_matrix=None, init_value=None):
    super().__init__(mo_matrix=mo_matrix, ao_matrix=ao_matrix)
    self.init_value = init_value


def build_fock_dft(dm_mo, t, mean_field, dipole_operator, laser_pulses):
  """Build Fock matrix for DFT with time-dependent perturbation
  
  Args:
    dm_mo: Density matrix in MO basis
    t: current time
    mean_field: PySCF RKS mean field object
    dipole_operator: DipoleOperator object with AO basis dipole operator
    laser_pulses: List of Pulse objects
    
  Returns:
    F_mo: Fock matrix in MO basis
  """
  # Convert density matrix (MO basis) to AO basis
  C = mean_field.mo_coeff
  dm_ao = C @ dm_mo @ C.T.conj()

  # Kohn-Sham Fock matrix construction in AO basis: Hcore + Coulomb + XC
  vxc = mean_field.get_veff(dm=dm_ao.real)
  F_ao = mean_field.get_hcore() + vxc

  # Calculate total laser field intensity at time t along each axis
  total_laser_E_x = 0.0
  total_laser_E_y = 0.0
  total_laser_E_z = 0.0
  
  for pulse in laser_pulses:
    field_value = pulse.get_laserpulse(t)
    if pulse.axis == "x":
      total_laser_E_x += field_value
    elif pulse.axis == "y":
      total_laser_E_y += field_value
    elif pulse.axis == "z":
      total_laser_E_z += field_value

  # Add perturbation from laser pulse in AO basis
  F_ao += -total_laser_E_x * dipole_operator.ao_matrix[0]
  F_ao += -total_laser_E_y * dipole_operator.ao_matrix[1]
  F_ao += -total_laser_E_z * dipole_operator.ao_matrix[2]

  # Transform Fock back to MO basis: F_mo = C^H * F_ao * C
  F_mo = C.T.conj() @ F_ao @ C
  return F_mo


def dm_time_derivative(t, dm, **kwargs):
  """Time derivative of density matrix (equation of motion)
  
  Args:
    t: current time
    dm: current density matrix
    **kwargs: keyword arguments containing:
      - mean_field: PySCF RKS object
      - dipole_operator: DipoleOperator object
      - laser_pulses: List of Pulse objects
      
  Returns:
    d_dm_dt: Time derivative of density matrix
  """
  mean_field = kwargs.get("mean_field")
  dipole_operator = kwargs.get("dipole_operator")
  laser_pulses = kwargs.get("laser_pulses")
  
  if any(x is None for x in [mean_field, dipole_operator, laser_pulses]):
    raise ValueError("mean_field, dipole_operator, and laser_pulses must be provided as kwargs")

  fock = build_fock_dft(dm, t, mean_field, dipole_operator, laser_pulses)
  commutator = fock @ dm - dm @ fock
  d_dm_dt = -1.0j * commutator
  
  return d_dm_dt


def td_dft_simulation(input_config):
  """Time-Dependent DFT Simulation
  
  Args:
    input_config (InputConfig): Configuration object from input.yaml
    
  Returns:
    dict: Dictionary with keys 'induced_dipole', 'energy', 'field', etc.
          containing time-series data
  """
  # Build molecule from input config
  mol = gto.Mole()
  mol.verbose = input_config.verbosity
  mol.atom = input_config.molecule
  mol.basis = input_config.basis
  mol.build()

  # Initialize mean field (RKS - Restricted Kohn-Sham)
  mean_field = dft.RKS(mol)
  mean_field.xc = "lda,vwn"  # Local Density Approximation
  mean_field.verbose = input_config.verbosity
  mean_field.kernel()

  # Create initial density matrix in MO basis from orbital occupancy
  dm0 = np.diag(mean_field.mo_occ)
  n_mo = mean_field.mo_coeff.shape[1]

  # Convert electron repulsion integrals (ERIs) to MO basis
  eri_mo = ao2mo.incore.full(mean_field._eri, mean_field.mo_coeff)
  eri_mo = ao2mo.restore(1, eri_mo, n_mo)

  # Prepare dipole operator in both AO and MO basis
  dipole_operator_ao = mol.intor("int1e_r")  # Shape: (3, nao, nao)
  dipole_operator_mo = np.einsum(
    "xab,ap,bq->xpq",
    dipole_operator_ao,
    mean_field.mo_coeff,
    mean_field.mo_coeff,
    optimize="optimal",
  )
  
  # Calculate initial dipole value along z-axis
  init_dipole_z = -1.0 * np.einsum("ij,ij->", dipole_operator_mo[2, :, :], dm0)
  dipole_operator = DipoleOperator(
    mo_matrix=dipole_operator_mo,
    ao_matrix=dipole_operator_ao,
    init_value=init_dipole_z
  )

  # Initialize density matrix as complex
  dm = np.array(dm0, dtype="complex")

  # Create time array
  time = np.arange(0.0, input_config.timeframe, input_config.dt)

  # Initialize output storage
  results = {
    "induced_dipole": [],
    "energy": [],
    "field": [],
    "time": time,
  }

  # Initialize cubefile generator if saving
  if input_config.save:
    cubefile_gen = input_config.cubefile_generator
    dm0_ao = mean_field.mo_coeff @ dm0 @ mean_field.mo_coeff.T.conj()
  else:
    cubefile_gen = None
    dm0_ao = None

  frame_counter = 0

  # Main time propagation loop
  for t in time:
    # Propagate density matrix using RK4
    dm = propagators.runge_kutta_4(
      t=t,
      y=dm,
      dt=input_config.dt,
      func=dm_time_derivative,
      kwargs={
        "mean_field": mean_field,
        "dipole_operator": dipole_operator,
        "laser_pulses": input_config.pulses,
      },
    )

    # Calculate induced dipole moment along z-axis
    dipole_z = -1.0 * np.einsum("ij,ij->", dipole_operator.mo_matrix[2, :, :], dm.real)
    induced_dipole_z = dipole_z - dipole_operator.init_value
    results["induced_dipole"].append(induced_dipole_z)

    # Calculate total laser field at this time
    total_field = sum(pulse.get_laserpulse(t) for pulse in input_config.pulses)
    results["field"].append(total_field)

    # Calculate energy
    # Energy = 0.5 * Tr(H_core * D + F * D) + E_nuc
    # For DFT: need to reconstruct from MO basis
    dm_ao = mean_field.mo_coeff @ dm @ mean_field.mo_coeff.T.conj()
    hcore_ao = mean_field.get_hcore()
    vxc_ao = mean_field.get_veff(dm=dm_ao.real)
    energy = 0.5 * np.trace(hcore_ao @ dm_ao + (hcore_ao + vxc_ao) @ dm_ao).real + mean_field.energy_nuc()
    results["energy"].append(energy)

    # Save cubefile if requested
    if input_config.save and frame_counter % input_config.frames_interval == 0:
      dm_ao_diff = (dm_ao - dm0_ao) * input_config.density_cutoff
      cubefile_gen.write(mol, dm_ao_diff)

    frame_counter += 1

  # Write cubefile metadata
  if input_config.save:
    cubefile_gen.write_metadata()

  return results
