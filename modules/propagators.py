# Runge Kutta, Magnus, ... to solve differential equations of motion

#runge kutta 4th order method
def runge_kutta_4(func, t, y, dt, *args, **kwargs):
    func_kwargs = kwargs.get("kwargs", {})
    k1 = func(t, y, **func_kwargs)
    k2 = func(t + 0.5 * dt, y + 0.5 * dt * k1, **func_kwargs)  # TODO?
    k3 = func(t + 0.5 * dt, y + 0.5 * dt * k2, **func_kwargs)
    k4 = func(t + dt, y + dt * k3, **func_kwargs)
    dm_new = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0  # Calculating weighted average
    return dm_new