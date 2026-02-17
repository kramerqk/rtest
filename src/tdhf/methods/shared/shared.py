import numpy as np
from typing import List
from typing_extensions import Literal

from tdhf.methods.shared.pulse import Pulse
from tdhf.modules.operators import Operator, DipoleOperator

"""
==================
  SAVE FUNCTIONS
==================

These funtions are called depending on what is supposed to be
saved according to the input config

All of them take a an instance of 'results' and append their
corresponding information
"""

def save_induced_dipoles(ic, results, dipoles_operator, dm, t):
  for calculable in ic.calculables:
    match calculable.name:
      case "induced_dipole_x" | "induced_dipole_y" | "induced_dipole_z":
        # Calculate induced dipole along each axis
        # and save it in 'results' 

        if not calculable.is_time_to_calculate(current_time=t):
          continue

        axis_name = calculable.name[-1]  # get x/y/z
        axis = int(chr(ord(axis_name)-72))
        induced_dipole_along_axis_decayed = dipoles_operator.get_decayed_induced_dipole_along_axis(axis,t,dm)
        results.data_handler.add_data_point(
          name=f"induced_dipole_{axis_name}",
          point=[t, induced_dipole_along_axis_decayed],
        )

def save_absorption_induced_dipoles(ic, results, dipoles_operator, dm, t):
  for axis_name in ["x", "y", "z"]:
    # Only store relevant dipole axis for this run
    if ic.calculate_absorption_spectrum:
      print(absorption_dipole_store_axes)
      if axis_name not in absorption_dipole_store_axes:
        continue
    # Reuse previous calculation if possible
    induced_dipole_along_axis_stored = results.data_handler.get_data(f"induced_dipole_{axis_name}", error_if_missing=False, type="List")
    if induced_dipole_along_axis_stored is not None:
      if t == induced_dipole_along_axis_stored[-1][0]:
        induced_dipole_along_axis_decayed = induced_dipole_along_axis_stored[-1][1]
    else:
      axis = int(chr(ord(axis_name)-72))
      induced_dipole_along_axis_decayed = dipoles_operator.get_decayed_induced_dipole_along_axis(axis,t,dm)

    results.data_handler.add_data_point(
      name=f"absorption_induced_dipole_{axis_name}",
      point=[t, induced_dipole_along_axis_decayed],
    )

def save_pulse_history(ic, results, t):
  pulses_x = [ic.pulses[i].get_laserpulse(t) for i in range(len(ic.pulses)) if ic.pulses[i].axis == "x"]
  pulses_y = [ic.pulses[i].get_laserpulse(t) for i in range(len(ic.pulses)) if ic.pulses[i].axis == "y"]
  pulses_z = [ic.pulses[i].get_laserpulse(t) for i in range(len(ic.pulses)) if ic.pulses[i].axis == "z"]
  
  # TODO: Add as additional_info the names of the pulses as saved in point in the order they are saved
  results.data_handler.add_data_point(
    name="pulse_history_x",
    point=[t, pulses_x],
    create_if_missing=True,
  )
  results.data_handler.add_data_point(
    name="pulse_history_y",
    point=[t, pulses_y],
    create_if_missing=True,
  )
  results.data_handler.add_data_point(
    name="pulse_history_z",
    point=[t, pulses_z],
    create_if_missing=True,
  )


def save_trace_deviation(results, dm, mol, t):
  # Check trace condition of density matrix in MO basis, that is
  # tr(dm) = n_electrons
  trace_deviation = np.trace(dm).real - mol.nelectron
  results.data_handler.add_data_point(
    name="trace_density_matrix",
    point=[t, trace_deviation],
    create_if_missing=True,
  )

"""
==================================
  SHARED COMPUTATIONAL FUNCTIONS
==================================

These functions are shared between all quantum chemistry methods
"""

def mo_to_ao_dm(rt, dm_mo):
  C = rt.mo_coeff
  return C @ dm_mo @ C.T.conj()

def update_fock(
  hcore: np.ndarray, 
  eri_mo: np.ndarray, 
  dm: np.ndarray, 
  dipole_operator: DipoleOperator, 
  laser_pulses: List[Pulse], 
  t: float,
  mean_field,
  DFT: bool
  ) -> np.ndarray:
  """
  Docstring for update_fock
  
  :param hcore: Matrix containing hcore integrals in MO basis: hcore[p,q] = <p|H^elec|q>
  :type hcore: np.ndarray
  :param eri_mo: 4d Matrix containing electron repulsion integrals in MO basis: eri_mo[p,q,r,s] = (pq|rs)
  :type eri_mo: np.ndarray
  :param dm: Density matrix in MO basis: dm[p,q] = <p|rho|q>
  :type dm: np.ndarray
  :param dipole_operator: Dipole operator in MO basis: dipole_operator[x/y/z,p,q] = <p|mu_{x/y/z}|q>
  :type dipole_operator: DipoleOperator
  :param laser_pulses: List of laser pulses: each pulse defines an intensity along an axis at time t
  :type laser_pulses: List[Pulse]
  :param t: Time t at which to evaluate the Fock matrix
  :type t: float
  :return: Updated Fock matrix: F[p,q] = <p|F|q>
  :rtype: np.ndarray
  """
  # CALCULATE FOCK FROM CURRENT (at time t) DM

  # add hcore (depends on basis functions only)
  fock = np.array(hcore, dtype="complex")  # TODO make global so reuse memory
  # add Coulomb term
  fock += np.einsum("pqrs,pq->rs", eri_mo, dm)
  # add Exchange term
  fock -= 0.5 * np.einsum("prqs,pq->rs", eri_mo, dm)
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
        
  fock += -1.0 * total_laser_E_x * dipole_operator.operator.mo_matrix[0, :, :]
  fock += -1.0 * total_laser_E_y * dipole_operator.operator.mo_matrix[1, :, :]
  fock += -1.0 * total_laser_E_z * dipole_operator.operator.mo_matrix[2, :, :]

  return fock

def dm_differential_eq_from_EOM(t, dm, mean_field, DFT, *args, **kwargs):
  """
  Updates Fock, calculates dm/dt using new fock. This can be used by propagator to propagate dm.
  
  In atomic units appears to be.
  """
  fock = kwargs.get("fock")
  hcore = kwargs.get("hcore")
  eri_mo = kwargs.get("eri_mo")
  dipole_operator = kwargs.get("dipole_operator")
  laser_pulses = kwargs.get("laser_pulses")

  if hcore is None or eri_mo is None or dipole_operator is None or laser_pulses is None:
    raise ValueError(
      f"hcore, eri_mo, dipole_operator, and laser_pulses must be provided as keyword arguments. \
                     Currently missing: {', '.join([name for name, val in [('hcore', hcore), ('eri_mo', eri_mo), ('dipole_operator', dipole_operator), ('laser_pulses', laser_pulses)] if val is None])}"
    )

  # CALCULATE FOCK DM COMMUTATOR

  commutator = fock @ dm - dm @ fock

  # CALCULATE TIME DERIVATIVE OF DM

  dm_dt = -1.0j * commutator

  return dm_dt
