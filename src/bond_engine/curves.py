"""Zero-coupon yield curve with log-linear discount factor interpolation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

import numpy as np

from bond_engine.daycount import year_fraction
from bond_engine.exceptions import CurveError
from bond_engine.types import DayCountConvention


@dataclass(frozen=True, slots=True)
class ZeroCurve:
    """Deterministic discount curve interpolating log-linearly on discount factors."""

    reference_date: date
    tenors: tuple[float, ...]
    discount_factors: tuple[float, ...]
    day_count: DayCountConvention = DayCountConvention.ACT_365F

    def __post_init__(self) -> None:
        if len(self.tenors) == 0:
            raise CurveError("ZeroCurve requires at least one tenor point.")
        if len(self.tenors) != len(self.discount_factors):
            raise CurveError("tenors and discount_factors must have identical lengths.")

        prev_t = 0.0
        for t, df in zip(self.tenors, self.discount_factors):
            if not math.isfinite(t) or t <= prev_t:
                raise CurveError(
                    f"Tenors must be finite and strictly increasing > 0; got {t} after {prev_t}."
                )
            if not math.isfinite(df) or df <= 0.0:
                raise CurveError(f"Discount factors must be finite and > 0; got {df} at t={t}.")
            prev_t = t

    @classmethod
    def from_zero_rates(
        cls,
        reference_date: date,
        tenors: Sequence[float],
        zero_rates: Sequence[float],
        compounding: str = "continuous",
        day_count: DayCountConvention = DayCountConvention.ACT_365F,
    ) -> ZeroCurve:
        """Construct a ZeroCurve from zero rates (continuous, annual, or semiannual)."""
        if len(tenors) != len(zero_rates):
            raise CurveError("tenors and zero_rates must have identical lengths.")
        dfs: list[float] = []
        for t, r in zip(tenors, zero_rates):
            if not math.isfinite(r):
                raise CurveError(f"Zero rate must be finite, got {r}")
            if compounding == "continuous":
                dfs.append(math.exp(-r * t))
            elif compounding == "annual":
                if 1.0 + r <= 0.0:
                    raise CurveError(f"Invalid annual rate {r}")
                dfs.append((1.0 + r) ** (-t))
            elif compounding == "semiannual":
                if 1.0 + 0.5 * r <= 0.0:
                    raise CurveError(f"Invalid semiannual rate {r}")
                dfs.append((1.0 + 0.5 * r) ** (-2.0 * t))
            else:
                raise CurveError(f"Unsupported compounding convention: {compounding}")
        return cls(
            reference_date=reference_date,
            tenors=tuple(float(t) for t in tenors),
            discount_factors=tuple(dfs),
            day_count=day_count,
        )

    def discount_factor(self, t: float) -> float:
        """Compute discount factor at year fraction t >= 0 via log-linear interpolation."""
        if not math.isfinite(t) or t < 0.0:
            raise CurveError(f"Tenor t must be finite and >= 0, got {t}")
        if t == 0.0:
            return 1.0
        return float(self.discount_factors_array(np.array([t], dtype=np.float64))[0])

    def discount_factors_array(self, t_array: np.ndarray) -> np.ndarray:
        """Vectorised log-linear discount factor evaluation for a 1D/ND array of tenors."""
        t_arr = np.asarray(t_array, dtype=np.float64)
        if np.any(~np.isfinite(t_arr)) or np.any(t_arr < 0.0):
            raise CurveError("All tenors must be finite and >= 0.")

        knot_t = np.concatenate(([0.0], np.asarray(self.tenors, dtype=np.float64)))
        knot_log_df = np.concatenate(([0.0], np.log(np.asarray(self.discount_factors, dtype=np.float64))))

        log_df = np.interp(t_arr, knot_t, knot_log_df)

        # Flat zero-rate extrapolation beyond max tenor
        t_max = knot_t[-1]
        over = t_arr > t_max
        if np.any(over):
            terminal_rate = -knot_log_df[-1] / t_max
            log_df = np.where(over, -terminal_rate * t_arr, log_df)

        return np.exp(log_df)

    def zero_rate(self, t: float) -> float:
        """Return the continuously-compounded zero rate at tenor t > 0."""
        if not math.isfinite(t) or t <= 0.0:
            raise CurveError(f"Tenor t must be finite and > 0 for zero_rate, got {t}")
        return -math.log(self.discount_factor(t)) / t

    def discount_factor_on_date(self, target_date: date) -> float:
        """Evaluate discount factor on a calendar date relative to reference_date."""
        if target_date < self.reference_date:
            raise CurveError(
                f"target_date ({target_date}) precedes curve reference_date ({self.reference_date})."
            )
        t = year_fraction(self.reference_date, target_date, self.day_count)
        return self.discount_factor(t)
