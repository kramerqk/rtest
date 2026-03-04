#!/usr/bin/env python3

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
from tdhf.modules.operators import Operator, DipoleOperator
from tdhf.methods.shared.shared import dm_differential_eq_from_EOM, update_fock, \
 mo_to_ao_dm, save_induced_dipoles, save_pulse_history, save_trace_deviation
from tdhf.logging.custom_logging import get_pyscf_verbosity

logger = logging.getLogger("tdhf.methods.tdhf")

# TODO: Remove 'absorption_dipole_store_axes' as it is operator specific
# TODO: Move molecule initialisation elsewhere
# TODO: Move operator preparation elsewhere
def td_hf_simulation(ic : InputConfig, pulses_isolated_along_axis: str | None = None) -> SimulationResults:

  # Copy ic to save in results
  ic_copy = copy.deepcopy(ic)
  results = SimulationResults(
    input_config=ic_copy,
    data_handler=DataHandler(check_duplicate_points=False),
  )
    
  # Initialize molecule
  mol = gto.Mole()  # Gaussian Type Orbitals
  mol.verbose = get_pyscf_verbosity(ic.log_level)
  mol.atom = ic.molecule  # Geometry of molecule
  mol.basis = ic.basis  # Basis set
  mol.build()  # Build molecular orbital basis

  if ic.save:
    ic.cubefile_generator.write_molecule(mol)

  # Guess initial density matrix
  # Will be diagonal matrix from orbital occupancies
  mean_field = scf.RHF(mol)
  mean_field.verbose = get_pyscf_verbosity(ic.log_level)
  mean_field.kernel()
  dm0 = np.diag(mean_field.mo_occ)

  dm = np.array(dm0, dtype="complex")
  n_mo = mean_field.mo_coeff.shape[1]

  # Convert ERIs and core Hamiltonian from AO to MO basis
  eri_mo = ao2mo.incore.full(mean_field._eri, mean_field.mo_coeff)
  eri_mo = ao2mo.restore(1, eri_mo, n_mo)  # shape (nmo, nmo, nmo, nmo)
  hcore = mean_field.get_hcore()
  hcore = np.einsum(
    "ab,ap,bq->pq", hcore, mean_field.mo_coeff, mean_field.mo_coeff, optimize="optimal"
  )

  # Prepare operators
  if ic.approximate_absorption_spectrum or ic.calculate_absorption_spectrum or any(
    calculable.name.startswith("induced_dipole") for calculable in ic.calculables
  ):
    # Use 'int1e_r' GTO integral ( \| rc \| \) from libcint
    # calculate dipole operator matrix in MO basis
    _dipole_operator_ao = mol.intor("int1e_r")

    # Convert dipole operator to matrix in MO basis
    _dipole_operator_mo = np.einsum(
      "xab,ap,bq->xpq",
      _dipole_operator_ao,
      mean_field.mo_coeff,
      mean_field.mo_coeff,
      optimize="optimal",
    )

    # Initialize operator and store initial values
    _operator_for_dipoles = Operator(mo_matrix=_dipole_operator_mo)
    dipoles_operator = DipoleOperator(
      operator=_operator_for_dipoles, 
      init_values=[
        -1.0 * np.einsum("ij,ij->", _dipole_operator_mo[0, :, :], dm0),
        -1.0 * np.einsum("ij,ij->", _dipole_operator_mo[1, :, :], dm0),
        -1.0 * np.einsum("ij,ij->", _dipole_operator_mo[2, :, :], dm0),
      ]
    )

  t_start, t_end = 0.0, ic.timeframe+ic.dt
  fock = np.zeros_like(hcore, dtype="complex")

  if hasattr(ic, "min_dt"):
    # NOTE: This is is just an approximation to the
    # actual number of steps, which is determined adaptively
    # Therefore, it should only be used for the progress bar
    n_steps = t_end / ic.min_dt
  else:
    n_steps = t_end / ic.dt

  with generate_progress_bar_object(time_units="fs", bar_width=30) as progress:
    task = progress.add_task(
      "Propagating",
      total=t_end,
      t=fmt_compact2(t_start),
      t_start=fmt_compact2(t_start),
      t_end=fmt_compact2(t_end),
      t_fs=fmt_compact2(t_start * AU_TO_FS),
      t_end_fs=fmt_compact2(t_end * AU_TO_FS),
      cubes="",  # Initialize cubes field
    )

    #============#
    # PROPAGATOR #
    #============#
    # Initialize propagator
    func_kwargs={
      "hcore": hcore,
      "eri_mo": eri_mo,
      "mean_field": mean_field,
      "dipole_operator": dipoles_operator,
      "laser_pulses": ic.pulses,
      "DFT": False,
      "fock": fock
      }
    match ic.propagation_type:
      case "rk":
        propagator = RungeKutta(dm_differential_eq_from_EOM, ic.dt, t_end, \
                                func_kwargs=func_kwargs)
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
          DFT=False,
          dt=ic.dt,
          update_fock_func=update_fock
        )
        
    propagator.set_initial_condition(0, dm0)
    # Only runge kutta propagators need set_method
    if hasattr(propagator, "set_method"):
      propagator.set_method(ic.propagation_method)

    # Initial density matrix is saved in AO for the calculation
    # of density differences in the cubefile
    dm0_ao = mo_to_ao_dm(mean_field, dm0)

    t = t_start
    t_idx = 0

    #===========#
    # MAIN LOOP #
    #===========#
    last_progress_update_time = t_start - (t_end - t_start) / 200 - 1 # Ensure immediate update at start
    while t < t_end:
      t_idx += 1
      
      # Update progress bar 200 times in total
      # if t_idx % max(1, n_steps // 200) == 0:
      # if t - last_progress_update_time >= (t_end - t_start) / 200:
      if True:
        last_progress_update_time = t
        cube_status = ""
        if ic.save:
          status = ic.cubefile_generator.get_status()
          cube_status = f" .cube-written={status['written']}/{status['total']}"
        progress.update(
          task, 
          completed=t, 
          t_fs=fmt_compact2(
            t * AU_TO_FS, 
            strip_trailing=False),
          cubes=cube_status)
      # progress.advance(task)

      #=====================#
      # DENSITY PROPAGATION #
      #=====================#
      # Perform density propagation using
      # runge kutta or magnus expansion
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
          DFT=False
        )
     
      # Update fock matrix
      fock[:] = local_fock

      #===========#
      # CUBEFILES #
      #===========#
      # Save cubefiles 
      if ic.save and t_idx % ic.frames_interval == 0:
        dm_ao = mo_to_ao_dm(mean_field, dm)
        dm_diff = (dm_ao - dm0_ao)
        ic.cubefile_generator.write(mol, dm_diff)

      #============================#
      # CALCULATION OF OBSERVABLES #
      #============================#
      
      # Save induced dipole for each axis in calculables
      axes_set_1 = [c.name[-1] for c in ic.calculables \
                    if c.name.startswith("induced_dipole") \
                    and c.is_time_to_calculate(current_time=t)]
      save_induced_dipoles(axes_set_1, results, dipoles_operator, dm, t)

      # Save induced dipole for absorption spectrum calculation
      if ic.approximate_absorption_spectrum: # 1 run, we need all axes
        axes_set_2 = [a for a in "xyz"]
      elif ic.calculate_absorption_spectrum: # 3 runs, we need only the axis along which we are calculating the absorption spectrum in this simulation run
        axes_set_2 = pulses_isolated_along_axis
      if axes_set_2 is not None:
        if ic.approximate_absorption_spectrum or ic.calculate_absorption_spectrum:
          save_induced_dipoles(axes_set_2, results, dipoles_operator, dm, t, \
                              prefix="absorption_")
      if ic.approximate_absorption_spectrum or ic.pulses is not None and len(ic.pulses) > 0:
        save_pulse_history(ic, results, t)
        
      #============#
      # VALIDATION #
      #============#
      # Trace condition
      save_trace_deviation(results, dm, mol, t)
      
  # Save metadata for cubefile visualisation
  if ic.save:
    ic.cubefile_generator.write_metadata(ic.simulation_method,ic.propagation_method, \
                                         ic.timeframe,ic.frames_interval)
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
    for a in "xyz":
      # delete all pulses not along axis i
      ic_copy.pulses = [pulse for pulse in ic.pulses if pulse.axis == a]
      if len(ic_copy.pulses) == 0:
        # TODO
        logger.warning(f"[TODO] No pulses along axis {a} for absorption spectrum calculation, skipping simulation run for this axis.")
      ic_copy.calculables = [c for c in ic.calculables if c.name.endswith(a)]
      print(f"Calculating absorption spectrum along axis {a} with {len(ic_copy.pulses)} pulses")
      # TODO only store absorption_induced_dipole_{a} in results so that plotter doesn't have to make the explicit choice
      sim_results.append(td_hf_simulation(ic_copy, pulses_isolated_along_axis=a))
  else:
    logger.info("Number of simulation runs: 1")
    sim_results.append(td_hf_simulation(ic))
    
  
  return sim_results
