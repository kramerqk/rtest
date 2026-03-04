import pytest

from rtest.modules.propagators import RungeKutta, AdaptiveTimestepRungeKutta
import numpy as np

"""
We consider the following ivp problems:
(1) y'(t) = 0.85 * y(t) with y(0) = 19
    => y(t) = 19 * e ** (0.85 * t)
(2) y'(t) = 6 * t + 3 * y + 5 with y(0) = 3
    => y(t) = 2 * e ** (-3 * t) + 2 * t + 1
"""
test_problems = [
  # Parameters are: f, t0, t_end, y0, f_analytical
  pytest.param(lambda t, x: 0.85 * x, 0, 3, 19, \
               lambda x: 19 * np.exp(0.85 * x), \
               id="problem 1"),
  pytest.param(lambda t, x: 6 * t - 3 * x + 5, 0, 3, 3, \
               lambda x: 2 * np.exp(-3 * x) + 2 * x + 1,
               id="problem 2")
]

# Fixed timestep methods
methods_fixed_dt = ["forward_euler", "explicit_midpoint", "heun", "rk4"]

# Adaptive timestep methods
methods_adaptive_dt = ["euler_heun", "fehlberg"]
accept_methods = [0,1] # 0: use lower-order approximation
                       # 1: use higher-order approximation

# Various timesteps
timesteps = [0.1 * 0.5**i for i in range(5)]

##############################
# FIXED TIMESTEP RUNGE KUTTA #
##############################

def tolerances(method, dt, y_analytical):
  """
  Returns the (1) absolute and (2) relative error tolerances
  for a given runge kutta method
  This function assumes that the i-th method inside 'methods_fixed_dt'
  produces an error in O(dt ** i)
  """
  err_abs = dt ** (2 * methods_fixed_dt.index(method)) * abs(y_analytical)
  err_rel = dt ** (methods_fixed_dt.index(method))
  return {"abs": err_abs, "rel": err_rel}

def compute_solution(f, t0, t_end, dt, y0, method):
  """
  Helper function that creates a runge kutta
  propagator and returns the numerical approximation
  for a given function 'f'
  """
  rk = RungeKutta(f, dt, t_end)
  rk.set_initial_condition(t0, y0)
  rk.set_method(method)
  y = rk.solve()
  return y

# -------------------------------------------------------#
# TEST #1: SINGLE RUNGE KUTTA METHOD WITH FIXED TIMESTEP #
# -------------------------------------------------------#

@pytest.mark.parametrize("f, t0, t_end, y0, f_analytical", test_problems)
@pytest.mark.parametrize("method", methods_fixed_dt)
@pytest.mark.parametrize("dt", timesteps)
def test_fixed_dt_runge_kutta(f, t0, t_end, y0, f_analytical, method, dt):
  y = compute_solution(f, t0, t_end, dt, y0, method)
  y_analytical = f_analytical(t_end)

  # Compare numerical result to analytical solution
  t = tolerances(method, dt, y_analytical)
  assert y == pytest.approx(y_analytical, **t)

# -----------------------------------#
# TEST #2: TIMESTEP CONVERGENCE TEST #
# -----------------------------------#

@pytest.mark.parametrize("f, t0, t_end, y0, f_analytical", test_problems)
@pytest.mark.parametrize("method", methods_fixed_dt)
def test_dt_convergence(f, t0, t_end, y0, f_analytical, method):
  """
  Tests for decreasing error as the timestep is decreased
  """
  errors = []

  for dt in timesteps:
    y = compute_solution(f, t0, t_end, dt, y0, method)
    y_analytical = f_analytical(t_end)
    errors.append(abs(y_analytical - y))

  assert errors == sorted(errors, reverse=True)

# ---------------------------------#
# TEST #3: METHOD CONVERGENCE TEST #
# ---------------------------------#

@pytest.mark.parametrize("f, t0, t_end, y0, f_analytical", test_problems)
@pytest.mark.parametrize("dt", timesteps)
def test_method_convergence(f, t0, t_end, y0, f_analytical, dt):
  """
  Tests for decreasing error as the order is increased
  Since 'methods' is ordered by the numerical accuracy, we expect
  the error to decrease inside the 'errors' list
  We first round the error to 10 digits to ignore very small
  differences between the runge kutta methods
  """
  errors = []

  for method in methods_fixed_dt:
    y = compute_solution(f, t0, t_end, dt, y0, method)
    y_analytical = f_analytical(t_end)
    errors.append(abs(y_analytical - y))

  assert errors == sorted(errors, reverse=True, key=lambda x: round(x, 10))

#################################
# ADAPTIVE TIMESTEP RUNGE KUTTA #
#################################

# ----------------------------------------------------------#
# TEST #4: SINGLE RUNGE KUTTA METHOD WITH ADAPTIVE TIMESTEP #
# ----------------------------------------------------------#

@pytest.mark.parametrize("f, t0, t_end, y0, f_analytical", test_problems)
@pytest.mark.parametrize("safety_factor, min_dt, max_dt, tolerance", [[0.9, 1e-6, 0.01, 1e-5]])
@pytest.mark.parametrize("method", methods_adaptive_dt)
@pytest.mark.parametrize("accept", accept_methods)
def test_adaptive_timestep_runge_kutta(
  f, t0, t_end, y0, safety_factor, min_dt, max_dt, tolerance, f_analytical, method, accept
):
  rk = AdaptiveTimestepRungeKutta(f, t_end, safety_factor, min_dt, max_dt, tolerance, accept)
  rk.set_initial_condition(t0, y0)
  rk.set_method(method)
  y = rk.solve()
  y_analytical = f_analytical(t_end)

  # Compare numerical result to analytical solution
  # Tolerance is multiplied by 1e3 when using the result from the
  # lower-order approximation
  assert y == pytest.approx(y_analytical, rel=1e-5*1e3**(1-accept))
