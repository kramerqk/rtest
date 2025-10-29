# Runge Kutta, Magnus, ... to solve differential equations of motion

#runge kutta 4th order method
def step(func, t, y, dt):
    k1 = func(t, y)
    k2 = func(t + 0.5 * dt, y + 0.5 * dt * k1)  # TODO?
    k3 = func(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = func(t + dt, y + dt * k3)
    dm_new = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0  # Calculating weighted average
    return dm_new