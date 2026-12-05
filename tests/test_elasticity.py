"""Tests for log-log price elasticity of demand estimation."""

import numpy as np
import pytest

from bond_engine.elasticity import estimate_price_elasticity
from bond_engine.exceptions import ValidationError


def test_elasticity_recovers_synthetic_dgp_and_is_deterministic() -> None:
    rng = np.random.default_rng(2026)
    n = 300
    prices = rng.uniform(85.0, 115.0, size=n)
    spread_bps = rng.uniform(50.0, 250.0, size=n)
    tenor_yrs = rng.uniform(1.0, 15.0, size=n)
    controls = np.column_stack([spread_bps, tenor_yrs])

    true_elasticity = -1.75
    noise = rng.normal(0.0, 0.05, size=n)
    log_q = 12.0 + true_elasticity * np.log(prices) + 0.002 * spread_bps - 0.03 * tenor_yrs + noise
    quantities = np.exp(log_q)

    res1 = estimate_price_elasticity(
        prices, quantities, controls, holdout_fraction=0.2, bootstrap_samples=400, seed=42
    )
    res2 = estimate_price_elasticity(
        prices, quantities, controls, holdout_fraction=0.2, bootstrap_samples=400, seed=42
    )

    assert res1 == res2
    assert res1.elasticity == pytest.approx(true_elasticity, abs=0.1)
    assert res1.ci_95_low < res1.elasticity < res1.ci_95_high
    assert res1.ci_95_low <= true_elasticity <= res1.ci_95_high
    assert res1.holdout_r2 > 0.85
    assert res1.holdout_rmse_log < 0.08
    assert res1.is_causal is False
    assert "not causal" in res1.disclaimer.lower()


def test_elasticity_rejects_invalid_inputs() -> None:
    p = np.array([100.0] * 12)
    q = np.array([500.0] * 12)
    with pytest.raises(ValidationError):
        # Zero variance in log(p) -> rank deficient
        estimate_price_elasticity(p, q)

    with pytest.raises(ValidationError):
        estimate_price_elasticity(np.linspace(90, 110, 12), np.array([-1.0] + [100.0] * 11))

    with pytest.raises(ValidationError):
        estimate_price_elasticity(np.linspace(90, 110, 12), np.array([float("nan")] + [100.0] * 11))
