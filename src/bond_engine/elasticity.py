"""Log-log price elasticity of demand estimator with controls, bootstrap CI, and holdout metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from bond_engine.exceptions import ValidationError
from bond_engine.types import ElasticityResult


def estimate_price_elasticity(
    prices: Sequence[float] | np.ndarray,
    quantities: Sequence[float] | np.ndarray,
    controls: Sequence[Sequence[float]] | np.ndarray | None = None,
    *,
    holdout_fraction: float = 0.2,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> ElasticityResult:
    """Estimate associational (non-causal) log-log price elasticity with controls and bootstrap 95% CI.

    Model:
        ln(Q_i) = beta_0 + elasticity * ln(P_i) + gamma^T X_i + u_i

    Note:
        This is a reduced-form observational correlation, NOT a causal demand curve.
    """
    p_arr = np.asarray(prices, dtype=np.float64)
    q_arr = np.asarray(quantities, dtype=np.float64)

    if p_arr.ndim != 1 or q_arr.ndim != 1 or len(p_arr) != len(q_arr):
        raise ValidationError("prices and quantities must be 1D arrays of identical length.")
    n_obs = len(p_arr)
    if n_obs < 10:
        raise ValidationError(f"At least 10 observations required for elasticity split, got {n_obs}.")
    if np.any(~np.isfinite(p_arr)) or np.any(~np.isfinite(q_arr)):
        raise ValidationError("prices and quantities must contain only finite numbers.")
    if np.any(p_arr <= 0.0) or np.any(q_arr <= 0.0):
        raise ValidationError("prices and quantities must be strictly > 0 for log-log regression.")
    if not (0.05 <= holdout_fraction <= 0.5):
        raise ValidationError(f"holdout_fraction must lie in [0.05, 0.5], got {holdout_fraction}.")
    if bootstrap_samples < 50:
        raise ValidationError(f"bootstrap_samples must be >= 50, got {bootstrap_samples}.")

    if controls is not None:
        c_arr = np.asarray(controls, dtype=np.float64)
        if c_arr.ndim == 1:
            c_arr = c_arr[:, None]
        if c_arr.ndim != 2 or c_arr.shape[0] != n_obs:
            raise ValidationError(
                f"controls must have shape ({n_obs}, k), got {c_arr.shape}."
            )
        if np.any(~np.isfinite(c_arr)):
            raise ValidationError("controls must contain only finite numbers.")
    else:
        c_arr = np.empty((n_obs, 0), dtype=np.float64)

    log_p = np.log(p_arr)
    log_q = np.log(q_arr)

    design = np.column_stack([np.ones(n_obs, dtype=np.float64), log_p, c_arr])
    n_features = design.shape[1]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_obs)
    n_holdout = max(2, int(round(n_obs * holdout_fraction)))
    n_train = n_obs - n_holdout
    if n_train <= n_features:
        raise ValidationError(
            f"Training sample size ({n_train}) must exceed number of parameters ({n_features})."
        )

    train_idx = perm[:n_train]
    hold_idx = perm[n_train:]

    x_train, y_train = design[train_idx], log_q[train_idx]
    x_hold, y_hold = design[hold_idx], log_q[hold_idx]

    if np.linalg.matrix_rank(x_train) < n_features:
        raise ValidationError("Training design matrix is rank-deficient (collinear predictors).")

    beta, _, _, _ = np.linalg.lstsq(x_train, y_train, rcond=None)
    intercept = float(beta[0])
    elasticity = float(beta[1])
    ctrl_coefs = tuple(float(v) for v in beta[2:])

    y_train_hat = x_train @ beta
    ss_res_tr = float(np.sum((y_train - y_train_hat) ** 2))
    ss_tot_tr = float(np.sum((y_train - np.mean(y_train)) ** 2))
    train_r2 = 1.0 - (ss_res_tr / ss_tot_tr) if ss_tot_tr > 0.0 else 0.0

    y_hold_hat = x_hold @ beta
    err_hold = y_hold - y_hold_hat
    holdout_rmse_log = float(np.sqrt(np.mean(err_hold ** 2)))
    holdout_mae_log = float(np.mean(np.abs(err_hold)))
    ss_res_ho = float(np.sum(err_hold ** 2))
    ss_tot_ho = float(np.sum((y_hold - np.mean(y_hold)) ** 2))
    holdout_r2 = 1.0 - (ss_res_ho / ss_tot_ho) if ss_tot_ho > 0.0 else 0.0

    q_hold_actual = q_arr[hold_idx]
    q_hold_pred = np.exp(np.clip(y_hold_hat, -50.0, 50.0))
    holdout_mape_qty = float(np.mean(np.abs(q_hold_actual - q_hold_pred) / q_hold_actual))

    # Seeded pairs bootstrap for 95% percentile CI on price elasticity
    boot_rng = np.random.default_rng(seed + 1)
    boot_elast = np.empty(bootstrap_samples, dtype=np.float64)
    for b in range(bootstrap_samples):
        b_idx = boot_rng.integers(0, n_train, size=n_train)
        b_beta, _, _, _ = np.linalg.lstsq(x_train[b_idx], y_train[b_idx], rcond=None)
        boot_elast[b] = b_beta[1]

    ci_low, ci_high = np.percentile(boot_elast, [2.5, 97.5])
    boot_se = float(np.std(boot_elast, ddof=1))

    return ElasticityResult(
        elasticity=elasticity,
        intercept=intercept,
        control_coefficients=ctrl_coefs,
        ci_95_low=float(ci_low),
        ci_95_high=float(ci_high),
        bootstrap_std_error=boot_se,
        train_r2=train_r2,
        holdout_r2=holdout_r2,
        holdout_rmse_log=holdout_rmse_log,
        holdout_mae_log=holdout_mae_log,
        holdout_mape_qty=holdout_mape_qty,
        n_train=n_train,
        n_holdout=n_holdout,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        is_causal=False,
    )
