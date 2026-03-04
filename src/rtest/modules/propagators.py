from rtest.modules.butcher_tableau import ButcherTableau
import numpy as np
from math import isnan, isinf
from scipy.linalg import expm, norm
from typing import Any, List

"""
Implements the following propagator:
- fixed timestep explicit runge kutta propagator
- adaptive timestep runge kutta propagator using an embedded approach
- magnus expansion

The density evolution in our simulation is given by the Von Neumann equation,
a first-order explicit ordinary differential equation:

dp/dt = -(i/hbar) * [H, p]

Here, the left side refers to the partial derivative wrt. t
Therefore, we are interested in solving equations of the form

y'(t) = f(t,y)

In the code below, these variable names are used, furthermore, the initial
value condition is written as y(t0) = y0

The 'Propagator' class and it's childs are derived from [sundnes2024]
"""

#########################
# PROPAGATOR BASE CLASS #
#########################

class Propagator:
  """
  Base class for propagators, assumes that child provides
  an 'advance' function to perform propagation steps

  Parameters:
  - f: f(t,y)
  - dt: step width
  - t_end: end of the propagation interval [t0, t_end]
  - func_kwargs: kwargs that are given to f(t,y)
  """
  def __init__(self, f, dt, t_end, func_kwargs={}):
    self.f = f
    self.dt = dt
    self.t_end = t_end
    self.func_kwargs = func_kwargs

  def set_initial_condition(self, t0, y0):
    """
    Sets the initial condition y(t0) = y0
    """
    self.t = t0
    self.y = y0

  def solve(self):
    """
    Returns y(t_end)
    """

    n = int((self.t_end - self.t) / self.dt) # number of timesteps
    for _ in range(n):
      self.advance()
    
    return self.y

  def advance(self):
    raise NotImplementedError("Base class has no function 'advance'.")

##############################
# FIXED TIMESTEP RUNGE-KUTTA #
##############################

class RungeKutta(Propagator):
  
  def set_method(self, method):
    self.bt = ButcherTableau(method)

  def advance(self):
    """
    Perform a single propagation step of size dt

    Returns
    - (y, t+dt, status) where y = y(t+dt) and status if true
      if the propagation has reached or passed t_end
    """
    if not hasattr(self, "bt"):
      raise RuntimeError("Runge-Kutta method not set, call set_method() first.")
    if not hasattr(self, "y"):
      raise RuntimeError("No intial condition set, \
                          call set_initial_condition() first.")

    f, t, y, dt = self.f, self.t, self.y, self.dt
    bt = self.bt
    
    # Calculate all slopes, e.g.
    # Euler method -> Correction slope via left endpoint rule
    # Heun method  -> Correction slope via trapezoid rule
    k = []
    for s in range(bt.stage):
      k_i = f(t + bt.c[s] * dt, \
              y + dt * sum([bt.a[s][j]*k[j] for j in range(bt.stage) \
              if bt.a[s][j] != 0]), **self.func_kwargs)
      k.append(k_i)

    # Calculate weighted sum of all slopes
    self.y =  y + self.dt * sum([bt.b[i]*k[i] for i in range(bt.stage)])
    self.t = self.t + self.dt

    return self.y, self.t, self.t >= self.t_end

###########################################
# ADAPTIVE TIMESTEP PROPAGATOR BASE CLASS #
###########################################

class AdaptiveTimestepPropagator(Propagator):
  def __init__(self, f, t_end, safety_factor, min_dt, max_dt, tolerance, \
               accept=0, exponent=None, func_kwargs={}):
    """
    Implements an embedded adaptive timestep runge kutta propagator

    Parameters:
    - safety_factor, min_dt, max_dt, tolerance as they are used in 
      eq. 4.4 in [sundnes2024]
    - accept: 0 to use the approximation of the lower-order method or
              1 to use the approximation of the higher-order method
              (-> local extrapolation)
    """
    super().__init__(f, 0, t_end, func_kwargs) # min_dt as start value for dt
    self.safety_factor = safety_factor
    self.min_dt = min_dt
    self.max_dt = max_dt
    self.tolerance = tolerance
    self.accept = accept
    self.exponent = exponent

  def _new_step_size(self, dt, local_error):
    """
    Calculates a new step size according to eq. 4.4 in [sundnes2024]
    """
    if isnan(local_error) or isinf(local_error):
      return self.min_dt
    
    # Avoid divsion by zero
    if local_error <= 0:
      return self.max_dt

    if self.exponent is None:
      exponent = (1 / (self.bt.stage + 1))
    else:
      exponent = self.exponent

    new_dt = self.safety_factor * (self.tolerance / local_error) ** exponent * dt
    return min(max(new_dt, self.min_dt), self.max_dt)

  def solve(self):
    """
    Returns y(t_end)
    """
    y, *_  = self.advance(intermediate_returns=False)
    return y

#################################
# ADAPTIVE TIMESTEP RUNGE-KUTTA #
#################################

class AdaptiveTimestepRungeKutta(AdaptiveTimestepPropagator):
  def set_method(self, method):
    self.bt = ButcherTableau(method)

  def advance(self, intermediate_returns=True):
    """
    Performs a single propagation step

    This function can be considered as a wrapper that calls '_advance_attempt'
    until the local error is smaller than set tolerance or the minimum
    step size is reached

    Parameters:
    - intermediate_returns: if true, return after each successful propagation
                            step, otherwise it returns the final value at
                            t_end
    Returns:
    - (y, t+dt, status) where y = y(t+dt) and status is true
      if the propagation has reached or passed t_end
    """
    if not hasattr(self, "bt"):
      raise RuntimeError("Runge-Kutta method not set, call set_method() first.")
    if not hasattr(self, "y"):
      raise RuntimeError("No intial condition set, \
                          call set_initial_condition() first.")
    local_t = self.t

    while local_t < self.t_end:
      y_new, local_error = self._advance_attempt()
      if local_error < self.tolerance or self.dt < self.min_dt:
        # accept propagation step
        local_t += self.dt
        self.t = local_t
        self.y = y_new
        self.dt = self._new_step_size(self.dt, local_error)
        self.dt = min(self.dt, self.t_end - local_t, self.max_dt)
        if intermediate_returns:
          return self.y, self.t, False
      else:
        # reject propagation step -> decrease dt
        self.dt = self._new_step_size(self.dt, local_error)

    return self.y, self.t, True

  def _advance_attempt(self):
    """
    Performs a potential propagation step and returns y(t+dt) together
    with the error estimate

    Returns:
    - (y, error) where y is an approximation of the lower-order
      or higher-order method and error is the error estimate
    """
    f, t, y, dt = self.f, self.t, self.y, self.dt
    bt = self.bt

    # Calculate all slopes, e.g.
    # Euler method -> Correction slope via left endpoint rule
    # Heun method  -> Correction slope via trapezoid rule
    k = []
    for s in range(bt.stage):
      k_i = f(t + bt.c[s] * dt, \
              y + dt * sum([bt.a[s][j]*k[j] for j in range(bt.stage) \
              if bt.a[s][j] != 0]), **self.func_kwargs)
      k.append(k_i)

    # Calculate approximation for higher-order and lower-order method
    # The difference between these two give an error estimate
    low = self.y + self.dt * sum([bt.b_hat[i]*k[i] for i in range(bt.stage)])
    high = self.y + self.dt * sum([bt.b[i]*k[i] for i in range(bt.stage)])
    error = np.linalg.norm(high - low)

    return [low, high][self.accept], error

####################
# MAGNUS EXPANSION #
####################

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
