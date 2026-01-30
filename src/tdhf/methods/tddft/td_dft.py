#!/usr/bin/env python
from typing import Union
import numpy as np

import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

from pyscf import ao2mo
from pyscf import dft
from pyscf import gto
from pyscf import tdscf

from tdhf.config.simulation_config import SimulationConfig
from tdhf.config.globals import HA_TO_EV, SPEED_OF_LIGHT
from tdhf.config.input_config import InputConfig
from tdhf.modules import propagators
from tdhf.cubefile.cubefile_generator import CubefileGenerator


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



def mo_time_derivative(t, C, **kwargs):
    """
    Time derivative of MO coefficients for real-time TDDFT.
    
    Args:
        t: current time
        C: MO coefficients (n_ao x n_occ) at time t
        kwargs:
            - mean_field: PySCF RKS object
            - dipole_operator: DipoleOperator object
            - laser_pulses: list of Pulse objects
    
    Returns:
        dC_dt: time derivative i dC/dt
    """
    mean_field = kwargs.get("mean_field")
    dipole_operator = kwargs.get("dipole_operator")
    laser_pulses = kwargs.get("laser_pulses")
    
    if any(x is None for x in [mean_field, dipole_operator, laser_pulses]):
        raise ValueError("mean_field, dipole_operator, and laser_pulses must be provided")
    
    # Compute density in AO basis
    dm_ao = C @ C.T.conj()  # occupied orbitals only
    
    # Build Fock in AO basis
    vxc = mean_field.get_veff(dm=dm_ao.real)
    F_ao = mean_field.get_hcore() + vxc
    
    # Add laser perturbation
    total_E = {"x":0.0, "y":0.0, "z":0.0}
    for pulse in laser_pulses:
        total_E[pulse.axis] += pulse.get_laserpulse(t)
    
    F_ao += -total_E["x"] * dipole_operator.ao_matrix[0]
    F_ao += -total_E["y"] * dipole_operator.ao_matrix[1]
    F_ao += -total_E["z"] * dipole_operator.ao_matrix[2]
    
    # Transform Fock to MO basis (C_ground^† F_ao C_ground)
    # Here we propagate in AO basis, so derivative in AO basis is simply:
    dC_dt = -1.0j * (F_ao @ C)
    return dC_dt




def td_dft_simulation(input_config: Union[InputConfig, SimulationConfig]):
  """Time-Dependent DFT Simulation
  
  Args:
    input_config: Configuration object (InputConfig or SimulationConfig)
    
  Returns:
    dict: Dictionary with keys 'induced_dipole', 'energy', 'field', etc.
          containing time-series data
  """
  
  input_config.validate()
  
  #print start message
  print("Starting TD-DFT simulation...")

  # Build molecule from input config
  mol = gto.Mole()
  from tdhf.logging.custom_logging import get_pyscf_verbosity
  mol.verbose = get_pyscf_verbosity(input_config.log_level)
  mol.atom = input_config.molecule
  mol.basis = input_config.basis
  mol.build()

  # Initialize mean field (RKS - Restricted Kohn-Sham)
  mean_field = dft.RKS(mol)
  mean_field.xc = "lda,vwn"  # Local Density Approximation
  mean_field.verbose = get_pyscf_verbosity(input_config.log_level)
  mean_field.kernel()


  # Number of occupied orbitals
  n_occ = int(np.sum(mean_field.mo_occ > 0))

  # Initial MO coefficient matrix (n_ao x n_occ)
  C0 = mean_field.mo_coeff[:, :n_occ].copy()  # take occupied orbitals
  C = C0.astype(np.complex128)

  # Initial density matrix in MO basis
  dm0 = C @ C.T.conj()
  n_mo = mean_field.mo_coeff.shape[1]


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
    dm0_ao = dm0.real
  else:
    cubefile_gen = None
    dm0_ao = None

  frame_counter = 0

  #save original mean field object for later use in LR-TDDFT comparison
  original_mean_field = mean_field

  # Main time propagation loop
  for t in time:
    # Propagate density matrix using RK4
    C = propagators.runge_kutta_4(
      t=t,
      y=C,
      dt=input_config.dt,
      func=mo_time_derivative,
      kwargs={
        "mean_field": mean_field,
        "dipole_operator": dipole_operator,
        "laser_pulses": input_config.pulses,
      },
    )
    # Reconstruct density matrix in MO basis
    dm = C @ C.T.conj()
    # Calculate induced dipole moment along z-axis
    dipole_z = -1.0 * np.einsum("ij,ij->", dipole_operator.ao_matrix[2, :, :], dm.real)
    induced_dipole_z = dipole_z - dipole_operator.init_value
    induced_dipole_z_decayed = induced_dipole_z * np.exp(-0.04*t)  # optional decay for visualization

    results["induced_dipole"].append(induced_dipole_z_decayed)

    # Calculate total laser field at this time
    total_field = sum(pulse.get_laserpulse(t) for pulse in input_config.pulses)
    results["field"].append(total_field)

    # Calculate energy
    # Energy = 0.5 * Tr(H_core * D + F * D) + E_nuc
    # For DFT: need to reconstruct from MO basis
    dm_ao = dm
    hcore_ao = mean_field.get_hcore()
    vxc_ao = mean_field.get_veff(dm=dm_ao.real)
    energy = 0.5 * np.trace(hcore_ao @ dm_ao + (hcore_ao + vxc_ao) @ dm_ao).real + mean_field.energy_nuc()
    results["energy"].append(energy)

    # Save cubefile if requested
    if input_config.save and frame_counter % input_config.frames_interval == 0:
      #printing progress
      print(f"Writing cubefile frame at time {t:.2f} a.u.")
      #calculate difference density with arbitrary scaling for visualization
      dm_ao_diff = (dm - dm0_ao) * 50 # scale factor for better visualization
      cubefile_gen.write(mol, dm_ao_diff)

    frame_counter += 1

  # Write cubefile metadata
  if input_config.save:
    cubefile_gen.write_metadata()

  #debug using plot:
  LR_comparision(results, input_config, original_mean_field)
  return results

def LR_comparision(results, input_config, original_mean_field, lr_energies=None):
  """Compare RT-TDDFT results with Linear Response TDDFT results."""
  print("Calculating LR-TDDFT excitation energies for comparison...")
  td = tdscf.TDDFT(original_mean_field)  # or TDDFT(mean_field)
  td.nstates = 10  # number of excited states to compute
  td.kernel()  # runs LR-TDDFT
  lr_energies = np.real(td.e) * HA_TO_EV  # convert to eV
  plot_dft_results(results, input_config, lr_energies=lr_energies)

def plot_dft_results(results, input_config, lr_energies=None):
    time = np.asarray(results.get("time"))
    dipoles = np.asarray(results.get("induced_dipole"))
    fields = np.asarray(results.get("field"))

    nt = len(time)

    induced_dipole = fft(dipoles)[1:nt//2]
    field_w = fft(fields)[1:nt//2]  # z-component of the field
    w = (fftfreq(n=nt))[1 : nt // 2] * ((2 * np.pi) / input_config.dt)  # angular frequency

    spec = ((4.0 * w * np.pi) / SPEED_OF_LIGHT) * np.imag(induced_dipole / field_w)


    
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(time, dipoles.real)  # ensure real values
    axes[0].set_xlabel("time / a.u.")
    axes[0].set_ylabel("induced dipole / a.u.")

    max_idx = min(100, len(w))
    axes[1].plot(w[:max_idx] * HA_TO_EV, spec[:max_idx])
    axes[1].set_xlabel("energy / eV")
    axes[1].set_ylabel("relative intensity / arb. unit")

    # Plot LR-TDDFT excitation energies
    if lr_energies is not None:
        for i, e in enumerate(lr_energies):
            if i == 0:
                axes[1].axvline(e, color='black', linestyle='--', label='LR-TDDFT')
            else:
                axes[1].axvline(e, color='black', linestyle='--')
        axes[1].legend()


    plt.tight_layout()
    plt.show()
