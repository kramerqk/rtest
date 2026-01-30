"""
Extrapolation utilities for time-dependent data.
"""

import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.signal import hilbert, find_peaks
from typing import Tuple, Optional
import logging

logger = logging.getLogger("tdhf.methods.extrapolate")


def _cosine_taper(n: int) -> np.ndarray:
    # 0 -> 1 smoothly
    x = np.linspace(0.0, 1.0, n)
    return 0.5 - 0.5 * np.cos(np.pi * x)

def damped_cosine(t: np.ndarray, A: float, gamma: float, omega: float, phi: float, C: float) -> np.ndarray:
    return A * np.exp(-gamma * t) * np.cos(omega * t + phi) + C


def undamped_cosine(t: np.ndarray, A: float, omega: float, phi: float, C: float) -> np.ndarray:
    return A * np.cos(omega * t + phi) + C


def exponential_decay(t: np.ndarray, A: float, gamma: float, C: float) -> np.ndarray:
    return A * np.exp(-gamma * t) + C


def extract_global_damping(times: np.ndarray, values: np.ndarray, use_full_signal: bool = True) -> Tuple[float, float]:
    # (unchanged from your version)
    if use_full_signal:
        t = times - times[0]
        y = values
    else:
        start_idx = int(0.3 * len(times))
        t = times[start_idx:] - times[start_idx]
        y = values[start_idx:]

    try:
        analytic_signal = hilbert(y - np.mean(y))
        envelope = np.abs(analytic_signal)

        envelope_max = np.max(envelope)
        envelope_threshold = 0.05 * envelope_max
        valid_mask = envelope > envelope_threshold

        if np.sum(valid_mask) < 5:
            logger.warning("Insufficient envelope data for damping estimation")
            return 0.0, 0.0

        t_valid = t[valid_mask]
        env_valid = envelope[valid_mask]

        try:
            log_env = np.log(env_valid + 1e-10)
            gamma_guess = -np.polyfit(t_valid, log_env, 1)[0]
            gamma_guess = max(gamma_guess, 0.0)

            popt, _ = curve_fit(
                exponential_decay,
                t_valid,
                env_valid,
                p0=[envelope_max, gamma_guess, 0.0],
                bounds=([0, 0, -np.inf], [np.inf, np.inf, np.inf]),
                maxfev=5000
            )

            _, gamma, offset = popt
            logger.info(f"Global envelope fit: γ={gamma:.6e} a.u.⁻¹, offset={offset:.6e}")
            return gamma, offset

        except Exception as e:
            logger.warning(f"Nonlinear envelope fit failed, using log-linear: {e}")
            log_env = np.log(env_valid + 1e-10)
            gamma = -np.polyfit(t_valid, log_env, 1)[0]
            gamma = max(gamma, 0.0)

            logger.info(f"Global envelope (log-linear): γ={gamma:.6e} a.u.⁻¹")
            return gamma, 0.0

    except Exception as e:
        logger.error(f"Global damping extraction failed: {e}")
        return 0.0, 0.0


# -----------------------------
# NEW: Shared-damping multimode fit
# Model: y(t) = c + exp(-gamma t) * Σ_k [a_k cos(w_k t) + b_k sin(w_k t)]
# -----------------------------

def _design_matrix_shared_gamma(t: np.ndarray, gamma: float, omegas: np.ndarray, include_linear_drift: bool = False) -> np.ndarray:
    e = np.exp(-gamma * t)
    cols = [np.ones_like(t)]
    if include_linear_drift:
        cols.append(t)  # slow drift term (not damped); optional

    for w in omegas:
        cols.append(e * np.cos(w * t))
        cols.append(e * np.sin(w * t))
    return np.column_stack(cols)


def _solve_linear_beta(t: np.ndarray, y: np.ndarray, gamma: float, omegas: np.ndarray,
                       weights: Optional[np.ndarray] = None, include_linear_drift: bool = False) -> np.ndarray:
    X = _design_matrix_shared_gamma(t, gamma, omegas, include_linear_drift=include_linear_drift)
    if weights is None:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return beta
    W = np.sqrt(weights)[:, None]
    beta, *_ = np.linalg.lstsq(W * X, (W[:, 0] * y), rcond=None)
    return beta


def _residuals_gamma_omegas(p: np.ndarray, t: np.ndarray, y: np.ndarray, K: int,
                           weights: Optional[np.ndarray], include_linear_drift: bool) -> np.ndarray:
    gamma = p[0]
    omegas = p[1:1 + K]
    beta = _solve_linear_beta(t, y, gamma, omegas, weights=weights, include_linear_drift=include_linear_drift)
    yhat = _design_matrix_shared_gamma(t, gamma, omegas, include_linear_drift=include_linear_drift) @ beta
    r = (yhat - y)
    return r * np.sqrt(weights) if weights is not None else r


def guess_omegas_from_fft(t: np.ndarray, y: np.ndarray, dt: float, K: int,
                          min_omega: float = 0.0, max_omega: float = np.inf) -> np.ndarray:
    """
    Rough omega guesses via FFT peak picking.
    Returns omegas in rad/time.
    """
    y0 = y - np.mean(y)
    Y = np.abs(np.fft.rfft(y0))
    freqs = np.fft.rfftfreq(len(y0), d=dt)  # cycles / time
    omegas = 2 * np.pi * freqs

    # Ignore omega=0 bin
    mask = (omegas > 0) & (omegas >= min_omega) & (omegas <= max_omega)
    if not np.any(mask):
        return np.array([1.0] * K, dtype=float)

    Y2 = Y[mask]
    w2 = omegas[mask]

    # pick K largest bins
    idx = np.argsort(Y2)[-K:]
    w_guess = np.sort(w2[idx])

    # If duplicates/too-close bins appear, jitter slightly to help optimizer
    for i in range(1, len(w_guess)):
        if np.isclose(w_guess[i], w_guess[i - 1], rtol=1e-6, atol=1e-12):
            w_guess[i] *= (1.0 + 1e-3 * i)

    return w_guess


def damped_cos_multimode_extrapolate_shared_gamma(
    times: np.ndarray | list,
    values: np.ndarray | list,
    dt: float,
    steps_beyond: int,
    K: int = 3,
    fit_fraction: float = 0.3,
    fit_from_end: bool = True,
    # gamma handling:
    use_global_gamma_guess: bool = True,
    fix_gamma: bool = False,
    gamma_bounds: Tuple[float, float] = (0.0, np.inf),
    omega_bounds: Tuple[float, float] = (0.0, np.inf),
    # fitting options:
    include_linear_drift: bool = False,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Multimode damped cosine extrapolation with a SINGLE shared damping gamma.

    Model:
      y(t) = c (+ d*t optional) + exp(-gamma t) * Σ_k [a_k cos(w_k t) + b_k sin(w_k t)]

    If fix_gamma=True, we don't optimize gamma; we only optimize omegas (or even skip omega optimization).
    """

    times = np.array(times, dtype=float)
    values = np.array(values, dtype=float)

    n_total = len(times)
    if n_total < 10:
        raise ValueError("Need at least 10 points to fit/extrapolate robustly.")

    # Choose fit window
    if fit_from_end:
        n_fit = max(int(n_total * fit_fraction), 20)
        fit_start_idx = n_total - n_fit
    else:
        fit_start_idx = 0
        n_fit = n_total

    t_fit = times[fit_start_idx:] - times[fit_start_idx]
    y_fit = values[fit_start_idx:]

    # Optional weights must match y_fit length
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape[0] != y_fit.shape[0]:
            raise ValueError("weights must have the same length as the fitted segment (y_fit).")

    # --- Initial gamma guess (prefer your envelope method) ---
    gamma0 = 0.01
    if use_global_gamma_guess:
        gamma_env, _ = extract_global_damping(times[fit_start_idx:], values[fit_start_idx:], use_full_signal=True)
        if gamma_env > 0:
            gamma0 = float(gamma_env)

    gamma0 = max(gamma0, 0.0)

    # --- Initial omega guesses (FFT peak pick on fit segment) ---
    omegas0 = guess_omegas_from_fft(t_fit, y_fit, dt=dt, K=K,
                                   min_omega=omega_bounds[0], max_omega=omega_bounds[1])

    # If user wants gamma fixed, we won't optimize it
    if fix_gamma:
        gamma_fit = np.clip(gamma0, gamma_bounds[0], gamma_bounds[1])
        omegas_fit = omegas0.copy()

        # Optional: still refine omegas with least_squares (but gamma held fixed)
        def res_omegas_only(w):
            beta = _solve_linear_beta(t_fit, y_fit, gamma_fit, w, weights=weights, include_linear_drift=include_linear_drift)
            yhat = _design_matrix_shared_gamma(t_fit, gamma_fit, w, include_linear_drift=include_linear_drift) @ beta
            r = (yhat - y_fit)
            return r * np.sqrt(weights) if weights is not None else r

        try:
            lo = np.full(K, omega_bounds[0], dtype=float)
            hi = np.full(K, omega_bounds[1], dtype=float)
            res = least_squares(res_omegas_only, omegas_fit, bounds=(lo, hi), max_nfev=5000)
            omegas_fit = res.x
        except Exception as e:
            logger.warning(f"Omega refinement with fixed gamma failed; using omega guesses. Reason: {e}")

        beta_fit = _solve_linear_beta(t_fit, y_fit, gamma_fit, omegas_fit, weights=weights, include_linear_drift=include_linear_drift)

    else:
        # Optimize gamma and omegas together (nonlinear), while beta is solved linearly inside residual
        p0 = np.array([gamma0, *omegas0], dtype=float)

        lo = np.array([gamma_bounds[0], *([omega_bounds[0]] * K)], dtype=float)
        hi = np.array([gamma_bounds[1], *([omega_bounds[1]] * K)], dtype=float)

        try:
            res = least_squares(
                _residuals_gamma_omegas,
                p0,
                bounds=(lo, hi),
                args=(t_fit, y_fit, K, weights, include_linear_drift),
                max_nfev=10000
            )
            gamma_fit = float(res.x[0])
            omegas_fit = np.array(res.x[1:1 + K], dtype=float)
            beta_fit = _solve_linear_beta(t_fit, y_fit, gamma_fit, omegas_fit, weights=weights, include_linear_drift=include_linear_drift)
        except Exception as e:
            logger.warning(f"Shared-gamma multimode fit failed; falling back to guesses. Reason: {e}")
            gamma_fit = float(np.clip(gamma0, gamma_bounds[0], gamma_bounds[1]))
            omegas_fit = omegas0
            beta_fit = _solve_linear_beta(t_fit, y_fit, gamma_fit, omegas_fit, weights=weights, include_linear_drift=include_linear_drift)

    # Log fitted params
    logger.info("Shared-gamma multimode fit parameters:")
    logger.info(f"  Modes K = {K}")
    logger.info(f"  gamma = {gamma_fit:.6e} a.u.⁻¹")
    for i, w in enumerate(omegas_fit):
        logger.info(f"  omega[{i}] = {w:.6e} rad/a.u.")

    # Build extrapolated times
    t_last = times[-1]
    t_extra = t_last + dt * (np.arange(1, steps_beyond + 1, dtype=float))

    # Predict on extrapolated range using the model fitted on t_fit=0 origin
    t_extra_rel = t_extra - times[fit_start_idx]
    X_extra = _design_matrix_shared_gamma(t_extra_rel, gamma_fit, omegas_fit, include_linear_drift=include_linear_drift)
    y_extra = X_extra @ beta_fit

    # ---- JOIN / BLEND SETTINGS ----
    join_points = 300  # e.g. 20–200; choose based on dt and oscillation period
    join_points = min(join_points, len(values))

    # Model prediction over the *last join_points of the original data*
    t_join_abs = times[-join_points:]
    t_join_rel = t_join_abs - times[fit_start_idx]
    X_join = _design_matrix_shared_gamma(t_join_rel, gamma_fit, omegas_fit, include_linear_drift=include_linear_drift)
    y_join_model = X_join @ beta_fit

    # Blend: early = data, late = model
    w = _cosine_taper(join_points)  # 0..1
    y_blend = (1.0 - w) * values[-join_points:] + w * y_join_model

    # Replace the tail of the original signal with the blended version
    values_smoothed = values.copy()
    values_smoothed[-join_points:] = y_blend
# Now build extrapolation as before, but append after smoothed data

    ext_times = np.concatenate([times, t_extra])
    ext_values = np.concatenate([values_smoothed, y_extra])

    logger.info(f"Extrapolated {steps_beyond} steps beyond timeframe")
    logger.info(f"Original points: {len(times)}, Extended points: {len(ext_times)}")

    return ext_times, ext_values

