from modules.propagators import *
import numpy as np

def rhs(t, u):
  return u

def exact(t):
  return np.exp(t)

for solver in ["forward_euler", "explicit_midpoint", "heun", "rk4"]:

  print(f"### Running Method - {solver} ###")
  print(f"{'dt':<5}{'solution':>18}{'error':>12}")

  rk = RungeKutta(rhs)
  rk.set_initial_condition(1)
  rk.set_method(solver)

  t0 = 0
  T = 3
  dt = 0.1

  for _ in range(10):
    t, u = rk.solve(t0, T, dt)
    print(f"{dt:3f},{u[-1]:>15.3e},{u[-1]-exact(T):>15.3e}")
    dt = dt * 0.5
