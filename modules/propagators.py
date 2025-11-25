from modules.butcher_tableau import ButcherTableau

class Propagator:
  """
  This class is adapted from [sundnes2024]
  """
  def __init__(self, f):
    self.f = f

  def set_initial_condition(self, u0):
    self.u0 = u0

  def solve(self, t0, T, dt):
    self.t = [t0]
    self.u = [self.u0]
    self.dt = dt

    assert hasattr(self, "u0"), "No intial condition set"

    N = int((T - t0) / dt)
    for n in range(N):
      self.n = n
      self.t.append(self.t[n] + self.dt)
      self.u.append(self.advance())

    return self.t, self.u

  def advance(self):
    raise NotImplementedError("Base class has no 'advance' function")

class RungeKutta(Propagator):
  def set_method(self, method):
    self.bt = ButcherTableau(method)

  def advance(self):
    u, f, n, t, dt = self.u, self.f, self.n, self.t, self.dt
    bt = self.bt
    k = []

    for s in range(bt.stage):
      k_s = f(t[n] + bt.c[s] * dt, \
              u[n] + dt * sum([bt.a[s][j]*k[j] for j in range(bt.stage) \
              if bt.a[s][j] != 0])) # only works for ERK
      k.append(k_s)

    return u[n] + self.dt * sum([bt.b[i]*k[i] for i in range(bt.stage)])
