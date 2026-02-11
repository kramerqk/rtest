from tdhf.modules.propagators import RungeKutta, AdaptiveTimestepRungeKutta
import numpy as np

def rhs(t, u):
  return u

def exact(t):
  return np.exp(t)

for solver in ["forward_euler", "explicit_midpoint", "heun", "rk4"]:

  print(f"### Running Method - {solver} ###")
  print(f"{'dt':<5}{'solution':>18}{'error':>12}")

  t0 = 0
  T = 3
  dt = 0.1

  for _ in range(10):
    rk = RungeKutta(rhs, dt)
    rk.set_initial_condition(1, t0)
    rk.set_method(solver)

    t, u = rk.solve(T)
    print(f"{dt:3f},{u:>15.3e},{u-exact(T):>15.3e}")
    dt = dt * 0.5

ark = AdaptiveTimestepRungeKutta(rhs, 0.5, 1e-6, 0.1, 1e-8)
ark.set_initial_condition(1,0)
ark.set_method("euler_heun")
t, u = ark.solve(3)
print(f"{u:15.3e},{u-exact(T):>15.3e}")
