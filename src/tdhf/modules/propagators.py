from tdhf.modules.butcher_tableau import ButcherTableau
import numpy as np
from math import isnan, isinf
from scipy.linalg import expm, norm
from typing import Any, List

class Propagator:
  """
  This class is adapted from [sundnes2024]
  """
  def __init__(self, f, dt, func_kwargs={}):
    self.f = f
    self.dt = dt
    self.func_kwargs = func_kwargs

  def set_initial_condition(self, u0, t0):
    self.u = u0
    self.t = t0

  def solve(self, T):
    assert hasattr(self, "u"), "No intial condition set"

    N = int((T - self.t) / self.dt)
    if N < 1:
      return self.advance() + (False,)
    #assert(self.advance() is not None)
    for n in range(N):
      if n < N - 1:
        return self.advance() + (False,)
      else:
        return self.advance() + (True,)

  def advance(self):
    raise NotImplementedError("Base class has no 'advance' function")

class RungeKutta(Propagator):
  
  def set_method(self, method):
    self.bt = ButcherTableau(method)

  def advance(self):
    u, f, t, dt = self.u, self.f, self.t, self.dt
    bt = self.bt
    k = []

    for s in range(bt.stage):
      k_s = f(t + bt.c[s] * dt, \
              u + dt * sum([bt.a[s][j]*k[j] for j in range(bt.stage) \
              if bt.a[s][j] != 0]), **self.func_kwargs) # only works for ERK
      k.append(k_s)

    self.u =  u + self.dt * sum([bt.b[i]*k[i] for i in range(bt.stage)])
    self.t = self.t + self.dt
    assert((self.u is not None) and (self.t is not None))
    return self.u, self.t

class AdaptiveTimestepPropagator(Propagator):
  def __init__(self, f, safety_factor, min_dt, max_dt, tolerance, accept="high", exponent=None, func_kwargs={}):
    self.f = f
    self.safety_factor = safety_factor
    self.min_dt = min_dt
    self.max_dt = max_dt
    self.tolerance = tolerance
    self.accept = accept
    self.exponent = exponent
    self.dt = 0.01
    self.func_kwargs = func_kwargs

  def new_step_size(self, dt, local_error):
    """
    Calculates new step size according to eq. 4.4
    """
    if isnan(local_error) or isinf(local_error):
      return self.min_dt

    if self.exponent is None:
      exponent = (1 / (self.bt.stage + 1))
    else:
      exponent = self.exponent

    new_dt = self.safety_factor * (self.tolerance / local_error) ** exponent * dt
    return  min(max(new_dt, self.min_dt), self.max_dt)

  def set_initial_condition(self, u0, t0):
    self.u = u0
    self.t = t0

  def solve(self, T):
    loc_t = self.t
    n_acc, n_rej = 0, 0

    while loc_t < T:
      u_new, loc_error = self.advance()
      print(loc_error)
      print(self.tolerance)
      if loc_error < self.tolerance or self.dt < self.min_dt:
        n_acc += 1
        loc_t += self.dt
        self.t = loc_t
        self.u = u_new
        self.dt = self.new_step_size(self.dt, loc_error)
        self.dt = min(self.dt, T - loc_t, self.max_dt)
        return self.u, self.t, False
      else:
        n_rej += 1
        self.dt = self.new_step_size(self.dt, loc_error)

      print(n_acc, n_rej)
    return None, None, True

    return ("done", "")

    print(n_acc, n_rej)

class AdaptiveTimestepRungeKutta(AdaptiveTimestepPropagator):
  def set_method(self, method):
    self.bt = ButcherTableau(method)

  def advance(self):
    u, f, t, dt = self.u, self.f, self.t, self.dt
    bt = self.bt
    k = []

    for s in range(bt.stage):
      k_s = f(t + bt.c[s] * dt, \
              u + dt * sum([bt.a[s][j]*k[j] for j in range(bt.stage) \
              if bt.a[s][j] != 0]), **self.func_kwargs) # only works for ERK
      k.append(k_s)

    low = self.u + self.dt * sum([bt.b_hat[i]*k[i] for i in range(bt.stage)])
    high = self.u + self.dt * sum([bt.b[i]*k[i] for i in range(bt.stage)])
    error = np.linalg.norm(high - low)

    if self.accept == "low":
      return low, error
    else:
      return high, error


class MagnusSCF(Propagator):
  """
  Magnus-SCF propagator for time-dependent density matrix evolution.
  
  This propagator uses a self-consistent field (SCF) approach combined with
  the Magnus expansion to propagate the density matrix.
  """
  
  def __init__(self, 
               hcore: np.ndarray,
               eri_mo: np.ndarray,
               dipole_operator: Any,
               laser_pulses: List[Any],
               mean_field: Any,
               DFT: bool,
               dt: float,
               update_fock_func: Any,
               convergence_threshold: float = 1e-16,
               func_kwargs={}):
    """
    Initialize the Magnus-SCF propagator.
    
    Args:
      hcore: Core Hamiltonian matrix
      eri_mo: Electron repulsion integrals in MO basis
      dipole_operator: Dipole operator for field-matter interaction
      laser_pulses: List of laser pulse objects
      mean_field: Mean field object
      DFT: Whether to use DFT (True) or Hartree-Fock (False)
      dt: Time step
      update_fock_func: Function to calculate Fock matrix
      convergence_threshold: SCF convergence criterion
      func_kwargs: Additional function keyword arguments
    """
    super().__init__(f=None, dt=dt, func_kwargs=func_kwargs)
    self.hcore = hcore
    self.eri_mo = eri_mo
    self.dipole_operator = dipole_operator
    self.laser_pulses = laser_pulses
    self.mean_field = mean_field
    self.DFT = DFT
    self.update_fock_func = update_fock_func
    self.convergence_threshold = convergence_threshold
  
  def advance(self):
    """
    Advance the density matrix by one time step using Magnus-SCF.
    
    Returns:
      tuple: (dm_new, t_new, fock_final) - Updated density matrix, time, and final Fock matrix
    """
    dm = self.u
    t = self.t
    dt = self.dt
    
    # Calculate initial Fock matrix at t
    F_0 = self.update_fock_func(
      hcore=self.hcore,
      eri_mo=self.eri_mo,
      dm=dm,
      dipole_operator=self.dipole_operator,
      laser_pulses=self.laser_pulses,
      t=t,
      mean_field=self.mean_field,
      DFT=self.DFT
    )
    
    # Initial guess for mid-point Fock matrix
    F_mid_guess = F_0
    dm_old = dm.copy()
    fock_final = F_0
    
    # SCF iterations
    while True:
      # Calculate time evolution operator
      U = expm(-1.0j * F_mid_guess * dt)
      
      # Propagate density matrix
      dm_new = U @ dm @ U.conj().T
      
      # Check convergence
      if norm(dm_new - dm_old)**2 < self.convergence_threshold:
        break
      
      dm_old = dm_new.copy()
      
      # Calculate Fock matrix at t+dt
      fock_end = self.update_fock_func(
        hcore=self.hcore,
        eri_mo=self.eri_mo,
        dm=dm_new,
        dipole_operator=self.dipole_operator,
        laser_pulses=self.laser_pulses,
        t=t + dt,
        mean_field=self.mean_field,
        DFT=self.DFT
      )
      
      # Update mid-point Fock matrix guess
      F_mid_guess = 0.5 * (F_0 + fock_end)
      fock_final = fock_end
    
    # Update propagator state
    self.u = dm_new
    self.t = t + dt
    
    return self.u, self.t, fock_final


# #TODO move these two functions into a class
# def calculate_time_evolution_operator(dm, F=None):
#   return expm(-1.0j * F * dt)

# def magnus_scf(
#     hcore: np.ndarray,
#     eri_mo: np.ndarray,
#     dm: np.ndarray,
#     dipole_operator: DipoleOperator,
#     laser_pulses: List[Pulse],
#     t: float,
#     dt: float,
#     mean_field: Any,
#     DFT: bool):
#   crit = 1e-16
#   F_0 = update_fock(
#     hcore=hcore,
#     eri_mo=eri_mo,
#     dm=dm,
#     dipole_operator=dipole_operator,
#     laser_pulses=laser_pulses,
#     t=t,
#     mean_field=mean_field,
#     DFT=DFT
#   )
#   F_mid_guess = F_0
#   dm_old = dm.copy()
#   while True:
#     print("-> Magnus-SCF iteration")
#     U = calculate_time_evolution_operator(dm,F_mid_guess)
#     dm_new = U @ dm @ U.conj().T
#     if norm((dm_new - dm_old))**2 < crit:
#       break
#     dm_old = dm_new.copy()
#     fock = update_fock(
#       hcore=hcore,
#       eri_mo=eri_mo,
#       dm=dm_new,
#       dipole_operator=dipole_operator,
#       laser_pulses=laser_pulses,
#       t=t+dt,
#       mean_field=mean_field,
#       DFT=DFT
#     ) # step 5 
#     F_mid_guess = 0.5 * (F_0 + fock)
#   return dm_new
