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


def _default_bounds(n_terms: int):
    lower = []
    upper = []
    for _ in range(n_terms):
        lower.extend([-np.inf, 0.0, 0.0, -2 * np.pi])
        upper.extend([np.inf, np.inf, np.inf, 2 * np.pi])
    return (np.array(lower), np.array(upper))


def _initial_guess_fft(time, y_train, n_terms: int):
    """Simple FFT-based frequency guess + generic damping/phase guesses."""
    dt = np.median(np.diff(time)) if len(time) > 1 else 1.0
    dominant_w = 1.0
    try:
        yf = np.fft.rfft(y_train - np.mean(y_train))
        xf = np.fft.rfftfreq(len(y_train), d=dt)
        idx = np.argmax(np.abs(yf[1:])) + 1 if len(yf) > 1 else 0
        dominant_w = 2 * np.pi * xf[idx] if idx > 0 else 1.0
        if not np.isfinite(dominant_w) or dominant_w <= 0:
            dominant_w = 1.0
    except Exception:
        dominant_w = 1.0

    A_guess = (np.max(y_train) - np.min(y_train)) / 2.0 if len(y_train) > 0 else 1.0
    gamma_guess = 0.01
    phi_guess = 0.0

    p0_list = []
    for _ in range(n_terms):
        p0_list.extend([A_guess / n_terms, gamma_guess, dominant_w, phi_guess])
    return np.array(p0_list, dtype=float)


def _rel_rmse(y_true, y_pred, eps=1e-12):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    scale = np.std(y_true)
    return float(rmse / (scale + eps))


def _auto_select_n_terms(
    time,
    value,
    max_terms=5,
    train_fraction=0.7,
    val_fraction=0.15,
    train_downsample=10,
    p0=None,
    bounds=None,
    maxfev=10000,
):
    """Automatically select optimal n_terms using train/val/test split.

    Strategy:
    - Train on first `train_fraction` of data
    - Validate on next `val_fraction`
    - Try n_terms from 1 to max_terms
    - Pick n_terms with lowest validation error
    - Use early stopping if validation error increases for 2 consecutive terms

    Returns:
        optimal_n_terms (int)
    """
    time = np.asarray(time)
    value = np.asarray(value)

    n = len(time)
    ntrain = max(3, int(n * train_fraction))
    nval = max(2, int(n * val_fraction))

    if ntrain + nval >= n - 2:
        # Not enough data for proper split, just return 2 as reasonable default
        return 2

    t_train = time[:ntrain:train_downsample]
    y_train = value[:ntrain:train_downsample]
    t_val = time[ntrain : ntrain + nval]
    y_val = value[ntrain : ntrain + nval]

    best_n_terms = 1
    best_error = np.inf
    errors = []
    early_stop_counter = 0

    for n_terms in range(1, max_terms + 1):
        try:
            # Generate initial guess for this n_terms
            if p0 is None:
                p0_curr = _initial_guess_fft(time, y_train, n_terms)
            else:
                p0_curr = p0

            if bounds is None:
                bounds_curr = _default_bounds(n_terms)
            else:
                bounds_curr = bounds

            # Fit on training data
            params_opt, _ = curve_fit(
                _damped_cos_model,
                t_train,
                y_train,
                p0=p0_curr,
                bounds=bounds_curr,
                maxfev=maxfev,
            )

            # Evaluate on validation data
            y_val_pred = _damped_cos_model(t_val, *params_opt)
            error = _rel_rmse(y_val, y_val_pred)
            errors.append(error)

            # Check if this is the best so far
            if error < best_error:
                best_error = error
                best_n_terms = n_terms
                early_stop_counter = 0
            else:
                early_stop_counter += 1

            # Early stopping: if error increases for 2 consecutive terms, stop
            if early_stop_counter >= 2:
                break

        except (RuntimeError, ValueError):
            # Fitting failed for this n_terms, likely overfitting
            errors.append(np.inf)
            early_stop_counter += 1
            if early_stop_counter >= 2:
                break

    return best_n_terms


def damped_cos_extrapolate(
    time,
    value,
    n_terms="auto",  # Changed: can now be int or 'auto'
    train_fraction=0.8,
    train_downsample=1,
    n_steps=100,
    p0=None,
    bounds=None,
    maxfev=10000,
    return_params=False,
):
    """Fit and extrapolate a sum of damped-cosine functions.

    Parameters:
        n_terms: int or 'auto'
            Number of damped cosine terms to fit.
            If 'auto', automatically selects optimal n_terms (1-5).
        train_downsample: int
            Use every Nth point for training (default=10 for speed).
            Set to 1 to use all points.

    Returns:
      - by default: (ext_time, ext_values)
      - if return_params=True: (ext_time, ext_values, params_opt)
    """
    time = np.asarray(time)
    value = np.asarray(value)
    if time.shape != value.shape:
        raise ValueError("time and value must have the same shape")

    if not (0.0 < train_fraction <= 1.0):
        raise ValueError("train_fraction must be in (0,1]")

    # Auto-select n_terms if requested
    if n_terms == "auto":
        n_terms = _auto_select_n_terms(
            time, value, max_terms=5, train_fraction=train_fraction, train_downsample=train_downsample
        )

    n_terms = int(n_terms)
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1")

    # training slice with downsampling
    ntrain = max(3, int(len(time) * train_fraction))
    t_train = time[:ntrain:train_downsample]
    y_train = value[:ntrain:train_downsample]

    # initial params
    if p0 is None:
        p0 = _initial_guess_fft(time, y_train, n_terms)
    else:
        p0 = np.asarray(p0, dtype=float)

    # bounds
    if bounds is None:
        bounds = _default_bounds(n_terms)

    # perform fit
    params_opt, _params_cov = curve_fit(
        _damped_cos_model, t_train, y_train, p0=p0, bounds=bounds, maxfev=maxfev
    )

    # build extended time axis and predict
    if len(time) < 2:
        raise ValueError("need at least two time points to extrapolate")
    dt = np.median(np.diff(time))
    total_len = len(time) + int(n_steps)
    start = time[0]
    ext_time = np.arange(start, start + total_len * dt, dt)[:total_len]
    ext_values = _damped_cos_model(ext_time, *params_opt)

    if return_params:
        return ext_time, ext_values, params_opt
    return ext_time, ext_values


def damped_cos_holdout_error(
    time,
    value,
    n_terms=1,
    train_fraction=2.0 / 3.0,
    p0=None,
    bounds=None,
    maxfev=10000,
):
    """Fit on the first `train_fraction` of (time,value) and measure error on the remainder.

    Returns:
      (val_error, params_opt)

    Intended for frequent 'should I stop?' checks with warm-start:
      next_p0 = params_opt
    """
    time = np.asarray(time)
    value = np.asarray(value)
    if time.shape != value.shape:
        raise ValueError("time and value must have the same shape")

    if not (0.0 < train_fraction < 1.0):
        raise ValueError("train_fraction must be in (0,1) for holdout validation")

    n_terms = int(n_terms)
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1")

    n = len(time)
    ntrain = max(3, int(n * train_fraction))
    if ntrain >= n - 2:
        raise ValueError("not enough points for a holdout segment")

    t_train = time[:ntrain]
    y_train = value[:ntrain]
    t_val = time[ntrain:]
    y_val = value[ntrain:]

    if p0 is None:
        p0 = _initial_guess_fft(time, y_train, n_terms)
    else:
        p0 = np.asarray(p0, dtype=float)

    if bounds is None:
        bounds = _default_bounds(n_terms)

    params_opt, _ = curve_fit(
        _damped_cos_model, t_train, y_train, p0=p0, bounds=bounds, maxfev=maxfev
    )

    y_val_pred = _damped_cos_model(t_val, *params_opt)
    err = _rel_rmse(y_val, y_val_pred)
    return err, params_opt