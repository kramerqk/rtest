#!/usr/bin/env python
import copy
from typing import List, Union
from typing_extensions import Literal
import numpy as np

from pyscf import ao2mo

from pyscf import gto, scf
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

from tdhf.config.simulation_config import SimulationConfig
from tdhf.methods.shared.data import DataHandler
from tdhf.methods.shared.progress import generate_progress_bar_object, fmt_compact2
from tdhf.methods.shared.results import SimulationResults
from tdhf.modules.propagators import RungeKutta, AdaptiveTimestepRungeKutta, MagnusSCF
from tdhf.cubefile.cubefile_generator import CubefileGenerator
from tdhf.cubefile.molecule_writer import *
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from pathlib import Path
import sys
from tdhf.config.globals import PROJECT_ROOT, AU_TO_FS

sys.path.append(str(PROJECT_ROOT))
from tdhf.modules import propagators  # import the module
#from settings import Cfg
#from visualization.threejs_dm import visualize_density_threejs
from tdhf.config.input_config import InputConfig
from tdhf.methods.shared.pulse import Pulse
from tdhf.methods.shared.calculable import Calculable
import tdhf.methods.shared.runtime_globals as runtime_globals

# from TDHF_Proto.modules import propagators
# from TDHF_Proto.methods.tdhf import tdhf_config

import logging
# 1. Get Logger
logger = logging.getLogger("tdhf.methods.tdhf")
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
"""   def __init__(self, mo_matrix=None, ao_matrix=None, init_value=None):
    super().__init__(mo_matrix=mo_matrix, ao_matrix=ao_matrix)
    self.init_value = init_value """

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
  if DFT:
    # For DFT, we need to calculate the effective potential V_eff from the density matrix
    # Convert dm from MO to AO basis
    dm_ao = mo_to_ao_dm(mean_field, dm_mo=dm)
    # Get V_eff in AO basis
    veff_ao = mean_field.get_veff(dm=dm_ao)
    # Convert V_eff back to MO basis
    veff_mo = np.einsum("ab,ap,bq->pq", veff_ao, mean_field.mo_coeff, mean_field.mo_coeff, optimize="optimal")
    # Construct Fock matrix
    fock = np.array(hcore, dtype="complex")
    fock += veff_mo
  else:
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


# DEF FOCK-DM COMMUTATOR FUNCTION


def dm_differential_eq_from_EOM(t, dm, mean_field, DFT, *args, **kwargs):
  """
  Updates Fock, calculates dm/dt using new fock. This can be used by propagator to propagate dm.
  
  In atomic units appears to be.
  """
  # fock = kwargs.get("fock")

  hcore = kwargs.get("hcore")
  eri_mo = kwargs.get("eri_mo")
  dipole_operator = kwargs.get("dipole_operator")
  laser_pulses = kwargs.get("laser_pulses")

  if hcore is None or eri_mo is None or dipole_operator is None or laser_pulses is None:
    raise ValueError(
      f"hcore, eri_mo, dipole_operator, and laser_pulses must be provided as keyword arguments. \
                     Currently missing: {', '.join([name for name, val in [('hcore', hcore), ('eri_mo', eri_mo), ('dipole_operator', dipole_operator), ('laser_pulses', laser_pulses)] if val is None])}"
    )

  # fock = update_fock(
  #   hcore=hcore,
  #   eri_mo=eri_mo,
  #   dm=dm,
  #   dipole_operator=dipole_operator,
  #   laser_pulses=laser_pulses,
  #   t=t,
  #   mean_field =mean_field,
  #   DFT=DFT
  # )
  
  fock = runtime_globals.get_variable("fock_matrix", error_if_missing=True)

  if fock is None:
    if len(args) > 0:
      fock = args[0]
    else:
      raise ValueError("Fock matrix must be provided as a keyword argument.")

  # CALCULATE FOCK DM COMMUTATOR

  commutator = fock @ dm - dm @ fock

  # CALCULATE TIME DERIVATIVE OF DM

  dm_dt = -1.0j * commutator

  return dm_dt

def td_hf_simulation(ic : InputConfig, absorption_dipole_store_axes: List[str] = []) -> SimulationResults:
  """Time-Dependent Hartree-Fock Simulation for H2 molecule under a Gaussian laser pulse
  Args:
    dt (float): time step in atomic units
    time_frame (int): number of time steps
  Returns:
  """
  
  # debug_list = []

  # copy ic to save in results
  ic_copy = copy.deepcopy(ic)
  results = SimulationResults(
    input_config=ic_copy,
    data_handler=DataHandler(check_duplicate_points=False),
  )
  # Setup Simulation method using von neumann equation:
  #if true -> use DFT, else HF
  #DFT = ic.use_DFT
  if ic.simulation_method == "dft":
    DFT = True
  else:
    DFT = False
    
  # DEFINE MOLECULE

  mol = gto.Mole()  # NOTE: Gaussian Type Orbitals
  from tdhf.logging.custom_logging import get_pyscf_verbosity
  mol.verbose = get_pyscf_verbosity(ic.log_level)
  mol.atom = ic.molecule  # geometry of molecule
  mol.basis = ic.basis  # basis set
  mol.build()  # build molecular orbital basis

  if ic.save:
    ic.cubefile_generator.write_molecule(mol)

  # CALCULATE DM0 USING RHF

  mean_field = scf.RHF(mol)
  mean_field.verbose = get_pyscf_verbosity(ic.log_level)
  mean_field.kernel()  # calculate orbitals using Restricted Hartree-Fock (time independant)

  dm0 = np.diag(
    mean_field.mo_occ
  )  # NOTE: Create density matrix (Diagonal) <-- from Orbital Occupancy (1D array)

  # INIT DM

  dm = np.array(dm0, dtype="complex")

  """   
  out_dir = "./out"

  rho0, _ = visualize_density_threejs(
    mol=mol,
    C_mo=mean_field.mo_coeff,
    D_mo=dm0,  # your MO-basis density matrix
    out_dir=out_dir,
    nx=60,
    ny=60,
    nz=60,
    padding=3.0,
    symmetrize=True,
    normalize=True,
    stem="density_initial",
  )
  logger.info("Wrote assets to", out_dir) """

  n_mo = mean_field.mo_coeff.shape[1]

  # CONVERT ERIs and HCORE AO TO MO BASIS

  eri_mo = ao2mo.incore.full(mean_field._eri, mean_field.mo_coeff)
  eri_mo = ao2mo.restore(1, eri_mo, n_mo)  # shape (nmo, nmo, nmo, nmo)

  hcore = mean_field.get_hcore()
  # transform hcore to mo basis
  hcore = np.einsum(
    "ab,ap,bq->pq", hcore, mean_field.mo_coeff, mean_field.mo_coeff, optimize="optimal"
  )

  # CALCULATE

  # PREPARE OPERATORS FOR OBSERVABLES IN MO BASIS

  # for observable in cfg.observables:
  #   match observable.name:
  #     case "induced_dipole":
  # calc_spectrum = True
  if ic.approximate_absorption_spectrum or ic.calculate_absorption_spectrum or any(
    calculable.name.startswith("induced_dipole") for calculable in ic.calculables
  ):
    # calculate dipole operator matrix in MO basis
    _dipole_operator_ao = mol.intor("int1e_r")  # (3, nao, nao)
    _dipole_operator_mo = np.einsum(
      "xab,ap,bq->xpq",
      _dipole_operator_ao,
      mean_field.mo_coeff,
      mean_field.mo_coeff,
      optimize="optimal",
    )
    _operator_for_dipoles = Operator(mo_matrix=_dipole_operator_mo)
    # store initial dipole value
    dipoles_operator = DipoleOperator(
      operator=_operator_for_dipoles, 
      init_values=[
        -1.0 * np.einsum("ij,ij->", _dipole_operator_mo[0, :, :], dm0),
        -1.0 * np.einsum("ij,ij->", _dipole_operator_mo[1, :, :], dm0),
        -1.0 * np.einsum("ij,ij->", _dipole_operator_mo[2, :, :], dm0),
      ]
    )
    runtime_globals.set_variable("dipole_operator", dipoles_operator)
    # globals.dipole_operator = dipoles_operator

  # DEF TIME ARRAY

  time = np.arange(0.0, ic.timeframe+ic.dt, ic.dt)

  # TIME LOOP
  
  t_start = float(time[0]) if len(time) else 0.0
  t_end = float(time[-1]) if len(time) else 0.0
  t_end_fs = t_end * AU_TO_FS

  with generate_progress_bar_object(time_units="fs", bar_width=30) as progress:
    task = progress.add_task(
      "Propagating",
      total=len(time),
      t=fmt_compact2(t_start),
      t_start=fmt_compact2(t_start),
      t_end=fmt_compact2(t_end),
      t_fs=fmt_compact2(t_start * AU_TO_FS),
      t_end_fs=fmt_compact2(t_end_fs),
      cubes="",  # Initialize cubes field
    )

    update_every = max(1, len(time) // 200)  # update ~200 times max

    # Initialize propagator
    func_kwargs={
      "hcore": hcore,
      "eri_mo": eri_mo,
      "mean_field": mean_field,
      "dipole_operator": dipoles_operator,
      "laser_pulses": ic.pulses,
      "DFT": DFT,
      }
    match ic.propagation_type:
      case "rk":
        propagator = RungeKutta(dm_differential_eq_from_EOM, ic.dt, func_kwargs=func_kwargs)
      case "adaptive_rk":
        """
        propagator = AdaptiveTimestepRungeKutta(dm_differential_eq_from_EOM, \
          ic.dt, ic.propagation_safety_factor, ic.min_dt, ic.max_dt, \
          ic.propagation_tolerance, ic.propagation_accept, \
          ic.propagation_exponent)
        """
        pass
      case "magnus":
        propagator = MagnusSCF(
          hcore=hcore,
          eri_mo=eri_mo,
          dipole_operator=dipoles_operator,
          laser_pulses=ic.pulses,
          mean_field=mean_field,
          DFT=DFT,
          dt=ic.dt,
          update_fock_func=update_fock
        )
        
    propagator.set_initial_condition(dm0, 0)
    # Only RK-based propagators need set_method
    if hasattr(propagator, 'set_method'):
      propagator.set_method(ic.propagation_method)

    # for t_idx, t in enumerate(time, description="[cyan]Propagating[/]")):  # TODO fix dt issue

    # Initial density matrix is saved in AO for the calculation
    # of density differences in the cubefile
    dm0_ao = mo_to_ao_dm(mean_field, dm0)

    # allocat fock matrix space
    runtime_globals.set_variable("fock_matrix", np.zeros_like(hcore, dtype="complex"))

    for t_idx, t in enumerate(time):
      
      # UPDATE PROGRESS BAR
      if t_idx % update_every == 0:
        cube_status = ""
        if ic.save:
          status = ic.cubefile_generator.get_status()
          cube_status = f" .cube-written={status['written']}/{status['total']}"
        progress.update(task, t_fs=fmt_compact2(t * AU_TO_FS, strip_trailing=False), cubes=cube_status)
      progress.advance(task)
      # PROPAGATE DM
      if ic.propagation_type == "magnus":
        dm, t, fock = propagator.advance()
        runtime_globals.get_variable("fock_matrix")[:] = fock  # update global fock matrix
      else:
        dm, t = propagator.advance()
        fock = update_fock(
          hcore=hcore,
          eri_mo=eri_mo,
          dm=dm,
          dipole_operator=runtime_globals.get_variable("dipole_operator"),
          laser_pulses=ic.pulses,
          mean_field=mean_field,
          t=t,
          DFT=DFT
        )
        runtime_globals.get_variable("fock_matrix")[:] = fock  # update global fock matrix

      #### SAVE CUBEFILES ####
      if ic.save and t_idx % ic.frames_interval == 0:
        dm_ao = mo_to_ao_dm(mean_field, dm)
        dm_diff = (dm_ao - dm0_ao) * 50
        ic.cubefile_generator.write(mol, dm_diff)
      
      #### CALCULATION OF OBSERVABLES ####
      
      def calc_induced_dipole_along_axis(axis: str) -> float:
        axis_map = {"x": 0, "y": 1, "z": 2}
        dipole_along_axis = -1.0 * np.einsum("ij,ij->", runtime_globals.get_variable("dipole_operator").operator.mo_matrix[axis_map[axis], :, :], np.real(dm)) # TODO why np.real?
        induced_dipole_along_axis = dipole_along_axis - runtime_globals.get_variable("dipole_operator").init_values[axis_map[axis]]
        return induced_dipole_along_axis
      
      for calculable in ic.calculables:
        match calculable.name:
          # case type starts with induced_dipole
          case "induced_dipole_x" | "induced_dipole_y" | "induced_dipole_z":
            # CALCULATE INDUCED DIPOLE ALONG AXIS
            if not calculable.is_time_to_calculate(current_time=t):
              continue
            axis = calculable.name[-1]  # get x/y/z
            induced_dipole_along_axis = calc_induced_dipole_along_axis(axis)
            # induced_dipole_z_decayed = induced_dipole_z * np.exp(-t / (cfg.time_frame * cfg.dt / 10))  # apply exponential decay to reduce noise in FT
            induced_dipole_along_axis_decayed = induced_dipole_along_axis * np.exp(
              -1.0 * 0.04 * t
            )  # apply exponential decay (lifespan of excited state)
            # observable.add_data_point(value=induced_dipole_along_axis_decayed, time=t) TODO fix observable class
            results.data_handler.add_data_point(
              name=f"induced_dipole_{axis}",
              point=[t, induced_dipole_along_axis_decayed],
            )

      # ic.cubefile_generator.write_metadata()
      
      if ic.approximate_absorption_spectrum or ic.calculate_absorption_spectrum:
        # make sure induced dipole is stored along relevant axes
        for axis in ["x", "y", "z"]:
          # only store relevant dipole axis for this run
          if ic.calculate_absorption_spectrum:
            if axis not in absorption_dipole_store_axes:
              continue
          # check if already calculated above, if so we can reuse
          induced_dipole_along_axis_stored = results.data_handler.get_data(f"induced_dipole_{axis}", error_if_missing=False, type="List")
          if induced_dipole_along_axis_stored is not None:
            if t == induced_dipole_along_axis_stored[-1][0]:
              induced_dipole_along_axis_decayed = induced_dipole_along_axis_stored[-1][1]
          else:
            induced_dipole_along_axis = calc_induced_dipole_along_axis(axis)
            induced_dipole_along_axis_decayed = induced_dipole_along_axis * np.exp(-1.0 * 0.04 * t)

          results.data_handler.add_data_point(
            name=f"absorption_induced_dipole_{axis}",
            point=[t, induced_dipole_along_axis_decayed],
          )
          
          
      get_field = True  # TODO make good data structure for observables (like a class or smth) so its cleaner to calculate and store

      need_save_pulses = any(
        [
          ic.approximate_absorption_spectrum,
          # or if a pulse exists in ic.pulses
          ic.pulses is not None and len(ic.pulses) > 0,
        ]
      )

      if need_save_pulses:
        pulses_x = [ic.pulses[i].get_laserpulse(t) for i in range(len(ic.pulses)) if ic.pulses[i].axis == "x"]
        pulses_y = [ic.pulses[i].get_laserpulse(t) for i in range(len(ic.pulses)) if ic.pulses[i].axis == "y"]
        pulses_z = [ic.pulses[i].get_laserpulse(t) for i in range(len(ic.pulses)) if ic.pulses[i].axis == "z"]
        
        # pulse_history_x = globals.get_variable("pulse_history_x", create_if_missing=[])
        # pulse_history_y = globals.get_variable("pulse_history_y", create_if_missing=[])
        # pulse_history_z = globals.get_variable("pulse_history_z", create_if_missing=[])
        
        # pulse_history_x.append([t, pulses_x])
        # pulse_history_y.append([t, pulses_y])
        # pulse_history_z.append([t, pulses_z])
        
        # TODO add as additional_info the names of the pulses as saved in point in the order they are saved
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
        
        pulse_history_last = [ic.pulses[i].get_laserpulse(t) for i in range(len(ic.pulses))]
      else:
        pulse_history_last = "(not saved)"
        
      
      #######benchmarks

      # output the deviation of the trace from the expected number of electrons
      trace_dm = np.trace(dm).real  # TODO why np.real?
      N_electrons = np.trace(dm0).real  # Expected value (number of electrons)
      trace_deviation = trace_dm - N_electrons
      results.data_handler.add_data_point(
        name="trace_density_matrix",
        point=[t, trace_deviation],
        create_if_missing=True,
      )
      

      #######

      get_energy = True
      if get_energy:
        # energy = np.einsum("ij,ji->", fock, dm).real maybve also work?
        energy = 0.5 * np.trace(hcore @ dm + fock @ dm) + mean_field.energy_nuc()
        if ic.log_level in ["VERBOSE", "DEBUG"]:
          # logger.debug_extra(
          #    "-> Time - %.3f - Field - %.3f - Dipole - %.3f - Energy - %.3f"
          #    .format(t, observable_values[-1][2], observable_values[-1][1], energy)
          # )
          # pulse_history_last = "(not saved)"
          # if globals.get_variable("pulse_history", error_if_missing=False) is not None:
          #   pulse_history_last = globals.get_variable("pulse_history")[-1]
          
          induced_dipoles = []
          for axis in [0,1,2]:
            axis_map = {0: "x", 1: "y", 2: "z"}
            induced_dipole_axis = results.data_handler.get_data(f"induced_dipole_{axis_map[axis]}", error_if_missing=False, type="List")
            if induced_dipole_axis is not None:
              induced_dipoles.append(induced_dipole_axis[-1][1]) # None if missing
            else:
              induced_dipoles.append(None)
              
          dipoles_str = r"\[" # because rich would interpret [ as starting a markup tag
          dipoles_str += ", ".join(
            "(not saved)" if x is None else f"{float(x):.6g}"
            for x in induced_dipoles
          )
          dipoles_str += r"]"
          
          # Pretty multi-line status message
          e = energy
          energy_str = (
            f"{float(np.real(e)):.6g}{float(np.imag(e)):+.3g}j"
            if np.iscomplexobj(e) and abs(np.imag(e)) > 0
            else f"{float(np.real(e)):.6g}"
          )

          msg = "\n".join(
            [
              "TDHF step:",
              f"  Time   : {t:.3f} a.u.",
              f"  Field  : {pulse_history_last} a.u.",
              f"  Dipoles: {dipoles_str} a.u.  (x, y, z)",
              f"  Energy : {energy_str} a.u.",
            ]
          )
          # logger.debug_extra(msg)
          # logger.debug_extra(
          #   f"-> Time - {t:.3f} a.u. - Field - {pulse_history_last} a.u. - Dipoles x, y, z - "
          #   f"{dipoles_str} a.u. - Energy - {energy:.3f} a.u."
          # )
  
  # # plot debug list
  # import matplotlib.pyplot as plt
  # fig, ax = plt.subplots()
  # for axis in ["x", "y", "z"]:
  #   if axis not in ["z"]:
  #     continue
  #   times = [item[1] for item in debug_list if item[0] == axis]
  #   dipoles = [item[2] for item in debug_list if item[0] == axis]
  #   ax.plot(times, dipoles, label=f"induced_dipole_{axis}")
  # ax.set_xlabel("Time (a.u.)")
  # ax.set_ylabel("Induced Dipole (a.u.)")
  # ax.set_title("Induced Dipole vs Time")
  # ax.legend()
  # plt.show()

  #### SAVE METADATA FOR CUBEFILES ####
  if ic.save:
    ic.cubefile_generator.write_metadata(ic.simulation_method,ic.propagation_method,ic.timeframe,ic.frames_interval)
    ic.cubefile_generator.close()
  
  return results
  

def tdhf(ic: SimulationConfig, method: Literal["tdhf", "dft"]) -> List[SimulationResults]:
  """Time-Dependent Hartree-Fock main function
  
  Example:
    ```python
    from tdhf import tdhf, SimulationConfig
    
    config = SimulationConfig.create(
        molecule="H2",
        basis="6-31g**",
        dt=0.01,
        timeframe=150.0,
    )
    results = tdhf(config, method="tdhf")
    ```
    
  Args:
    ic: Configuration for the simulation
    method: Simulation method to use ("tdhf" or "dft")
    
  Returns:
    List of SimulationResults (1 per run).
    - If calculate_absorption_spectrum is True, 3 runs are performed (pulses split along x, y, z)
    - If approximate_absorption_spectrum is True, a single run is performed
    - Else, a single run is performed
    
  
  """
  logger.info(f"Starting TDHF simulation with method: {method}")

  # convert to InputConfig instance for internal use.
  # TODO convert internal code to utilize SimulationConfig throughout
  ic = InputConfig.from_simulation_config(ic, simulation_method=method)

  ic.validate()

  sim_results = []

  print(f"Calculate absorption spectrum: {ic.calculate_absorption_spectrum}")
  # If calculate absorption spectrum is true we need to do 3 simulations, one for each axis
  if ic.calculate_absorption_spectrum:
    logger.info(f"Number of simulation runs: 3 (calculate_absorption_spectrum is True, splitting pulses along x, y, z)")
    ic_copy = copy.deepcopy(ic)
    for a in ["x", "y", "z"]:
      # delete all pulses not along axis i
      ic_copy.pulses = [pulse for pulse in ic.pulses if pulse.axis == a]
      if len(ic_copy.pulses) == 0:
        # TODO
        logger.warning(f"[TODO] No pulses along axis {a} for absorption spectrum calculation, skipping simulation run for this axis.")
      ic_copy.calculables = [c for c in ic.calculables if c.name.endswith(a)]
      print(f"Calculating absorption spectrum along axis {a} with {len(ic_copy.pulses)} pulses")
      # TODO only store absorption_induced_dipole_{a} in results so that plotter doesn't have to make the explicit choice
      sim_results.append(td_hf_simulation(ic_copy, absorption_dipole_store_axes=[a]))
  else:
    logger.info(f"Number of simulation runs: 1")
    sim_results.append(td_hf_simulation(ic))
    
  
  return sim_results
