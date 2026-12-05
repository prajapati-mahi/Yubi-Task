"""Tests for zero-curve log-linear DF interpolation, Z-spread, YTW, and risk metrics."""

from datetime import date
import math
import pytest

from bond_engine.curves import ZeroCurve
from bond_engine.exceptions import CurveError
from bond_engine.pricing import price_from_curve, price_from_yield, solve_ytm, solve_z_spread
from bond_engine.types import (
    BondSpec,
    BondType,
    CallScheduleEntry,
    DayCountConvention,
    Frequency,
)


def test_zero_curve_log_linear_discount_factors() -> None:
    settle = date(2026, 1, 1)
    curve = ZeroCurve(
        reference_date=settle,
        tenors=(1.0, 2.0, 5.0),
        discount_factors=(math.exp(-0.04 * 1.0), math.exp(-0.045 * 2.0), math.exp(-0.05 * 5.0)),
    )
    assert curve.discount_factor(0.0) == pytest.approx(1.0)
    assert curve.discount_factor(1.0) == pytest.approx(math.exp(-0.04))
    # Midpoint t=1.5 should be geometric mean of DF(1.0) and DF(2.0)
    expected_15 = math.sqrt(curve.discount_factor(1.0) * curve.discount_factor(2.0))
    assert curve.discount_factor(1.5) == pytest.approx(expected_15, rel=1e-12)
    # Extrapolation beyond t=5.0 uses flat terminal continuously-compounded zero rate (5%)
    assert curve.discount_factor(10.0) == pytest.approx(math.exp(-0.05 * 10.0), rel=1e-12)

    with pytest.raises(CurveError):
        ZeroCurve(reference_date=settle, tenors=(2.0, 1.0), discount_factors=(0.9, 0.95))
    with pytest.raises(CurveError):
        curve.discount_factor(-0.5)


def test_z_spread_round_trip_and_curve_pricing() -> None:
    settle = date(2026, 1, 1)
    curve = ZeroCurve.from_zero_rates(
        reference_date=settle,
        tenors=(0.5, 1.0, 2.0, 5.0),
        zero_rates=(0.04, 0.042, 0.045, 0.048),
        compounding="continuous",
    )
    bond = BondSpec(
        bond_id="CURVE-BOND",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_rate=0.055,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    true_z = 0.0125  # 125 bps
    priced = price_from_curve(bond, settle, curve, z_spread=true_z)
    recovered_z = solve_z_spread(bond, settle, curve, priced.clean_price, price_type="clean")
    assert recovered_z == pytest.approx(true_z, abs=1e-11)


def test_callable_ytw_selects_minimum_across_call_dates_and_maturity() -> None:
    # Premium bond (coupon 8%, priced around 106): likely called early at 101 -> YTC < YTM
    bond = BondSpec(
        bond_id="CALL-YTW",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_rate=0.08,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.THIRTY_360,
        bond_type=BondType.CALLABLE,
        call_schedule=(
            CallScheduleEntry(date(2027, 1, 1), 101.0),
            CallScheduleEntry(date(2028, 1, 1), 100.5),
        ),
    )
    res = solve_ytm(bond, date(2026, 1, 1), price=106.0, price_type="clean")
    assert res.ytm is not None and res.ytw is not None
    assert res.ytw < res.ytm
    assert res.worst_date == date(2027, 1, 1)


def test_zero_coupon_pricing_and_duration() -> None:
    bond = BondSpec(
        bond_id="ZERO-PRICE",
        issue_date=date(2026, 1, 1),
        maturity_date=date(2031, 1, 1),
        coupon_rate=0.0,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365F,
        bond_type=BondType.ZERO_COUPON,
    )
    res = price_from_yield(bond, date(2026, 1, 1), ytm=0.05)
    t = 1826.0 / 365.0
    expected_p = 100.0 * ((1.0 + 0.025) ** (-2.0 * t))
    assert res.dirty_price == pytest.approx(expected_p, rel=1e-12)
    assert res.accrued_interest == 0.0
    assert res.macaulay_duration == pytest.approx(t, rel=1e-12)
