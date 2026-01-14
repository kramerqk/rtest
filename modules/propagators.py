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

'''
class AdaptiveTimestepPropagator(Propagator):
  def __init__(self, f, safety_factor, min_dt, max_dt, tolerance):
    self.f = f
    self.safety_factor = safety_factor
    self.min_dt = min_dt
    self.max_dt = max_dt
    self.tolerance = tolerance

  def new_step_size(self, dt, local_error):
    """
    Calculates new step size according to eq. 4.4
    """
    new_dt = safety_factor * (self.tolerance / local_error) ** (1 / (self.order + 1)) * dt
    return min(max(new_dt, self.min_dt), self.max_dt)

  def solve(self, t_span):
    t0, T = t_span
    self.u = [self.u0]
    
    self.n = 0
    self.dt = 0.1 / np.linalg.norm(self.f(t0, self.u0))

    loc_t = t0
    while loc_t < T:
      u_new, loc_error = self.advance()
      if loc_error < tol or self.dt < self.min_dt:
        loc_t += self.dt
        self.t.append(loc_t)
        self.u.append(u_new)
        self.dt = self.new_step_size(self.dt, loc_error)
        self.dt = self.new_step_size(self.dt, loc_error)
        self.dt = min(self.dt, T - loc_t, max_dt)
        self.n += 1
      else:
        self.dt = self.new_step_size(self.dt, loc_error)
    return [self.t], [self.u]

class RungeKuttaPair(AdaptiveTimestepPropagator):
  def __init__(self, order_a, oder_b):
    self.order_a = order_a
    self.oder_b = oder_b

  # TODO: translate orders to name

'''
