#!/usr/bin/env python3

import sys
import copy
import numpy as np
import logging
from typing import List
from typing_extensions import Literal

from pyscf import ao2mo, gto, scf

from tdhf.config.simulation_config import SimulationConfig
from tdhf.methods.shared.data import DataHandler
from tdhf.methods.shared.progress import generate_progress_bar_object, fmt_compact2
from tdhf.methods.shared.results import SimulationResults
from tdhf.modules.propagators import RungeKutta, AdaptiveTimestepRungeKutta, MagnusSCF
from tdhf.config.globals import AU_TO_FS
from tdhf.config.input_config import InputConfig
from tdhf.methods.shared.pulse import Pulse
from tdhf.modules.operators import Operator, DipoleOperator
from tdhf.methods.shared.shared import *

# 1. Get Logger
logger = logging.getLogger("tdhf.methods.tdhf")

def td_hf_simulation(ic : InputConfig, absorption_dipole_store_axes: List[str] = []) -> SimulationResults:
  """Time-Dependent Hartree-Fock Simulation for H2 molecule under a Gaussian laser pulse
  Args:
    dt (float): time step in atomic units
    time_frame (int): number of time steps
  Returns:
  """

  # copy ic to save in results
  ic_copy = copy.deepcopy(ic)
  results = SimulationResults(
    input_config=ic_copy,
    data_handler=DataHandler(check_duplicate_points=False),
  )
  # Setup Simulation method using von neumann equation:
  #if true -> use DFT, else HF
  #DFT = ic.use_DFT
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

  # DEF TIME ARRAY
  time = np.arange(0.0, ic.timeframe+ic.dt, ic.dt)

  # TIME LOOP
  
  t_start = float(time[0]) if len(time) else 0.0
  t_end = float(time[-1]) if len(time) else 0.0
  t_end_fs = t_end * AU_TO_FS

  # allocat fock matrix space
  fock = np.zeros_like(hcore, dtype="complex")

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
      "fock": fock
      }
    match ic.propagation_type:
      case "rk":
        propagator = RungeKutta(dm_differential_eq_from_EOM, ic.dt, t_end, func_kwargs=func_kwargs)
      case "adaptive_rk":
        propagator = AdaptiveTimestepRungeKutta(dm_differential_eq_from_EOM, \
          ic.dt, ic.propagation_safety_factor, ic.min_dt, ic.max_dt, \
          ic.propagation_tolerance, t_end, ic.propagation_accept, \
          ic.propagation_exponent)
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
        
    propagator.set_initial_condition(0, dm0)
    # Only RK-based propagators need set_method
    if hasattr(propagator, "set_method"):
      propagator.set_method(ic.propagation_method)

    # Initial density matrix is saved in AO for the calculation
    # of density differences in the cubefile
    dm0_ao = mo_to_ao_dm(mean_field, dm0)


    t = t_start
    t_idx = 0
    while t < t_end:
      t_idx += 1
      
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
        dm, t, local_fock = propagator.advance()
      else:
        dm, t, finished = propagator.advance()
        local_fock = update_fock(
          hcore=hcore,
          eri_mo=eri_mo,
          dm=dm,
          dipole_operator=dipoles_operator,
          laser_pulses=ic.pulses,
          mean_field=mean_field,
          t=t,
          DFT=DFT
        )
      
      fock[:] = local_fock

      if finished:
        break

      #### SAVE CUBEFILES ####
      if ic.save and t_idx % ic.frames_interval == 0:
        dm_ao = mo_to_ao_dm(mean_field, dm)
        dm_diff = (dm_ao - dm0_ao) * 50
        ic.cubefile_generator.write(mol, dm_diff)
      
      #### CALCULATION OF OBSERVABLES ####
      
      def calc_induced_dipole_along_axis(axis: str) -> float:
        axis_map = {"x": 0, "y": 1, "z": 2}
        dipole_along_axis = -1.0 * np.einsum("ij,ij->", dipoles_operator.operator.mo_matrix[axis_map[axis], :, :], np.real(dm)) # TODO why np.real?
        induced_dipole_along_axis = dipole_along_axis - dipoles_operator.init_values[axis_map[axis]]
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
        
      else:
        pass
        
      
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
    logger.info("Number of simulation runs: 3 (calculate_absorption_spectrum is True, splitting pulses along x, y, z)")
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
    logger.info("Number of simulation runs: 1")
    sim_results.append(td_hf_simulation(ic))
    
  
  return sim_results
