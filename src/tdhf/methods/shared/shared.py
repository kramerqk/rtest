import numpy as np
from typing import List
from typing_extensions import Literal
from tdhf.methods.shared.pulse import Pulse

from tdhf.modules.operators import Operator, DipoleOperator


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
        # logger.debug("matched x")
        total_laser_E_x += pulse.get_laserpulse(t)
      case "y":
        # logger.debug("matched y")
        total_laser_E_y += pulse.get_laserpulse(t)
      case "z":
        # logger.debug("matched z")
        total_laser_E_z += pulse.get_laserpulse(t)
        
  # logger.debug energies such that we can see if htey are != 0 even if they are extremely small with high precision
  # logger.debug(f"DEBUG: total_laser_E_x at time {t}: {total_laser_E_x:.10e}")
  # logger.debug(f"DEBUG: total_laser_E_y at time {t}: {total_laser_E_y:.10e}")
  # logger.debug(f"DEBUG: total_laser_E_z at time {t}: {total_laser_E_z:.10e}")


  fock += -1.0 * total_laser_E_x * dipole_operator.operator.mo_matrix[0, :, :]  # interaction along x-axis
  fock += -1.0 * total_laser_E_y * dipole_operator.operator.mo_matrix[1, :, :]  # interaction along y-axis
  fock += -1.0 * total_laser_E_z * dipole_operator.operator.mo_matrix[2, :, :]  # interaction along z-axis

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


