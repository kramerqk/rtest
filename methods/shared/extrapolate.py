from scipy.optimize import curve_fit
import numpy as np


def _damped_cos_model(t, *params):
    """Sum of N damped-cosine terms.

    params: [A1, gamma1, w1, phi1, A2, gamma2, w2, phi2, ...]
    """
    t = np.asarray(t)
    y = np.zeros_like(t, dtype=float)
    if len(params) == 0:
        return y
    N = len(params) // 4
    for i in range(N):
        A = params[4 * i]
        gamma = params[4 * i + 1]
        w = params[4 * i + 2]
        phi = params[4 * i + 3]
        y = y + A * np.exp(-gamma * t) * np.cos(w * t + phi)
    return y


def damped_cos_extrapolate(time, value, n_terms=1, train_fraction=0.8, n_steps=100, p0=None, bounds=None, maxfev=10000):
    """Fit and extrapolate a sum of damped-cosine functions.

    Returns (ext_time, ext_values, params_opt, params_cov).
    """
    time = np.asarray(time)
    value = np.asarray(value)
    if time.shape != value.shape:
        raise ValueError("time and value must have the same shape")

    if not (0.0 < train_fraction <= 1.0):
        raise ValueError("train_fraction must be in (0,1]")

    n_terms = int(n_terms)
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1")

    # training slice
    ntrain = max(3, int(len(time) * train_fraction))
    t_train = time[:ntrain]
    y_train = value[:ntrain]

    # default initial params: simple FFT-based guess for frequency
    if p0 is None:
        dt = np.median(np.diff(time)) if len(time) > 1 else 1.0
        try:
            yf = np.fft.rfft(y_train - np.mean(y_train))
            xf = np.fft.rfftfreq(len(y_train), d=dt)
            idx = np.argmax(np.abs(yf[1:])) + 1 if len(yf) > 1 else 0
            dominant_w = 2 * np.pi * xf[idx] if idx > 0 else 1.0
            if dominant_w <= 0:
                dominant_w = 1.0
        except Exception:
            dominant_w = 1.0

        A_guess = (np.max(y_train) - np.min(y_train)) / 2.0 if len(y_train) > 0 else 1.0
        gamma_guess = 0.01
        phi_guess = 0.0

        p0_list = []
        for _ in range(n_terms):
            p0_list.extend([A_guess / n_terms, gamma_guess, dominant_w, phi_guess])
        p0 = np.array(p0_list, dtype=float)
    else:
        p0 = np.asarray(p0, dtype=float)

    # default bounds
    if bounds is None:
        lower = []
        upper = []
        for _ in range(n_terms):
            lower.extend([-np.inf, 0.0, 0.0, -2 * np.pi])
            upper.extend([np.inf, np.inf, np.inf, 2 * np.pi])
        bounds = (np.array(lower), np.array(upper))

    # perform fit
    params_opt, params_cov = curve_fit(_damped_cos_model, t_train, y_train, p0=p0, bounds=bounds, maxfev=maxfev)

    # build extended time axis and predict
    if len(time) < 2:
        raise ValueError("need at least two time points to extrapolate")
    dt = np.median(np.diff(time))
    total_len = len(time) + int(n_steps)
    start = time[0]
    ext_time = np.arange(start, start + total_len * dt, dt)[:total_len]
    ext_values = _damped_cos_model(ext_time, *params_opt)

    return ext_time, ext_values, params_opt, params_cov
