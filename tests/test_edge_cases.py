"""Edge-case, malformed input, zero-time yield, and batch isolation tests."""

from datetime import date
import math
import pytest

from bond_engine.batch import price_batch_from_yields, solve_ytm_batch
from bond_engine.exceptions import UndefinedYieldError, ValidationError
from bond_engine.pricing import price_from_yield, solve_ytm
from bond_engine.schedule import generate_schedule
from bond_engine.types import (
    AmortizationEntry,
    BondSpec,
    BondType,
    DayCountConvention,
    Frequency,
)


def test_zero_day_count_time_to_maturity_30_360_july_30_to_31_raises() -> None:
    """30/360 from Jul 30 to Jul 31 has zero day-count time -> yield is undefined."""
    bond = BondSpec(
        bond_id="ZERO-TIME-30360",
        issue_date=date(2025, 7, 31),
        maturity_date=date(2026, 7, 31),
        coupon_rate=0.05,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360,
    )
    settle = date(2026, 7, 30)
    with pytest.raises(UndefinedYieldError):
        price_from_yield(bond, settle, ytm=0.05)
    with pytest.raises(UndefinedYieldError):
        solve_ytm(bond, settle, price=100.0, price_type="clean")


def test_nan_inf_and_impossible_prices_rejected() -> None:
    bond = BondSpec(
        bond_id="EDGE-PRICES",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_rate=0.05,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.THIRTY_360,
    )
    settle = date(2026, 1, 1)

    for bad_price in (float("nan"), float("inf"), float("-inf"), -10.0, 0.0):
        with pytest.raises(ValidationError):
            solve_ytm(bond, settle, price=bad_price, price_type="dirty")

    with pytest.raises(ValidationError):
        price_from_yield(bond, settle, ytm=float("nan"))

    with pytest.raises(ValidationError):
        price_from_yield(bond, settle, ytm=-2.0)  # 1 + (-2)/2 == 0


def test_malformed_term_sheets_rejected() -> None:
    with pytest.raises(ValidationError):
        BondSpec(
            bond_id="",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_rate=0.05,
        )
    with pytest.raises(ValidationError):
        BondSpec(
            bond_id="BAD-DATES",
            issue_date=date(2026, 1, 1),
            maturity_date=date(2025, 1, 1),
            coupon_rate=0.05,
        )
    with pytest.raises(ValidationError):
        BondSpec(
            bond_id="NEG-CPN",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_rate=-0.01,
        )
    with pytest.raises(ValidationError):
        BondSpec(
            bond_id="ZERO-WITH-CPN",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_rate=0.05,
            bond_type=BondType.ZERO_COUPON,
        )
    with pytest.raises(ValidationError):
        BondSpec(
            bond_id="OVER-AMORT",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2027, 1, 1),
            coupon_rate=0.05,
            amortization_schedule=(
                AmortizationEntry(date(2025, 1, 1), 60.0),
                AmortizationEntry(date(2026, 1, 1), 60.0),
            ),
        )


def test_leap_year_and_month_end_schedule_stability() -> None:
    bond = BondSpec(
        bond_id="LEAP-EOM",
        issue_date=date(2024, 2, 29),
        maturity_date=date(2028, 2, 29),
        coupon_rate=0.04,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ISDA,
        eom=True,
    )
    sched = generate_schedule(bond)
    assert [cf.accrual_end for cf in sched] == [
        date(2025, 2, 28),
        date(2026, 2, 28),
        date(2027, 2, 28),
        date(2028, 2, 29),
    ]
    res = price_from_yield(bond, date(2024, 2, 29), ytm=0.04)
    assert math.isfinite(res.clean_price)


def test_batch_isolation_one_bad_bond_does_not_stop_others() -> None:
    good_1 = BondSpec(
        bond_id="GOOD-1",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_rate=0.05,
    )
    bad_zero_time = BondSpec(
        bond_id="BAD-ZERO-TIME",
        issue_date=date(2025, 7, 31),
        maturity_date=date(2026, 7, 31),
        coupon_rate=0.05,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360,
    )
    good_2 = BondSpec(
        bond_id="GOOD-2",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_rate=0.06,
    )

    out_y = price_batch_from_yields(
        [good_1, bad_zero_time, good_2],
        [date(2026, 1, 1), date(2026, 7, 30), date(2026, 1, 1)],
        [0.05, 0.05, float("nan")],
    )
    assert len(out_y.results) == 1
    assert out_y.results[0].bond_id == "GOOD-1"
    assert len(out_y.errors) == 2
    assert {e.bond_id for e in out_y.errors} == {"BAD-ZERO-TIME", "GOOD-2"}

    out_p = solve_ytm_batch(
        [good_1, bad_zero_time, good_2],
        [date(2026, 1, 1), date(2026, 7, 30), date(2026, 1, 1)],
        [99.0, 100.0, -5.0],
    )
    assert len(out_p.results) == 1
    assert out_p.results[0].bond_id == "GOOD-1"
    assert len(out_p.errors) == 2
