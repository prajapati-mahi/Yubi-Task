"""Tests for calendars, business-day rolls, backward schedules, stubs, EOM, and structures."""

from datetime import date
import pytest

from bond_engine.calendars import adjust_date
from bond_engine.schedule import generate_schedule, truncate_schedule_at_call
from bond_engine.types import (
    AmortizationEntry,
    BondSpec,
    BondType,
    BusinessDayConvention,
    CallScheduleEntry,
    DayCountConvention,
    Frequency,
)


def test_business_day_rolls_and_holidays() -> None:
    holidays = frozenset({date(2026, 5, 1)})
    # 2026-05-01 is Friday (holiday), Sat May 2, Sun May 3 -> Mon May 4
    assert adjust_date(date(2026, 5, 1), BusinessDayConvention.FOLLOWING, holidays) == date(2026, 5, 4)
    assert adjust_date(date(2026, 5, 1), BusinessDayConvention.PRECEDING, holidays) == date(2026, 4, 30)

    # Month-end Saturday 2026-10-31 -> FOLLOWING is Nov 2, MODIFIED_FOLLOWING rolls back to Oct 30
    assert adjust_date(date(2026, 10, 31), BusinessDayConvention.FOLLOWING) == date(2026, 11, 2)
    assert adjust_date(date(2026, 10, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 10, 30)


def test_backward_schedule_eom_and_short_front_stub() -> None:
    # Issue 2024-01-15, Maturity 2025-02-28 (EOM), semiannual -> regular boundaries 2024-08-31, 2025-02-28
    # Short front stub: 2024-01-15 -> 2024-08-31? Wait: backward from 2025-02-28 (-6m = 2024-08-31, -12m = 2024-02-29)
    # So 2024-01-15 -> 2024-02-29 is a short front stub with ref_start = 2023-08-31!
    bond = BondSpec(
        bond_id="EOM-STUB",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 2, 28),
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        eom=True,
    )
    sched = generate_schedule(bond)
    assert len(sched) == 3
    assert sched[0].is_stub is True
    assert sched[0].accrual_start == date(2024, 1, 15)
    assert sched[0].accrual_end == date(2024, 2, 29)
    assert sched[0].ref_start == date(2023, 8, 31)
    assert sched[0].ref_end == date(2024, 2, 29)
    assert sched[1].accrual_start == date(2024, 2, 29)
    assert sched[1].accrual_end == date(2024, 8, 31)
    assert sched[2].accrual_start == date(2024, 8, 31)
    assert sched[2].accrual_end == date(2025, 2, 28)
    assert sched[2].principal_amount == pytest.approx(100.0)


def test_zero_coupon_and_amortising_principal_conservation() -> None:
    zero = BondSpec(
        bond_id="ZERO-1",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_rate=0.0,
        bond_type=BondType.ZERO_COUPON,
        face_value=1000.0,
    )
    z_sched = generate_schedule(zero)
    assert len(z_sched) == 1
    assert z_sched[0].coupon_amount == 0.0
    assert z_sched[0].principal_amount == pytest.approx(1000.0)

    amort = BondSpec(
        bond_id="AMORT-1",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        coupon_rate=0.08,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360,
        bond_type=BondType.AMORTISING,
        amortization_schedule=(AmortizationEntry(date(2026, 1, 1), 40.0),),
    )
    a_sched = generate_schedule(amort)
    assert len(a_sched) == 2
    assert a_sched[0].coupon_amount == pytest.approx(8.0)
    assert a_sched[0].principal_amount == pytest.approx(40.0)
    assert a_sched[1].notional_start == pytest.approx(60.0)
    assert a_sched[1].coupon_amount == pytest.approx(60.0 * 0.08)
    assert a_sched[1].principal_amount == pytest.approx(60.0)
    assert sum(cf.principal_amount for cf in a_sched) == pytest.approx(100.0)


def test_callable_truncation_on_and_between_coupons() -> None:
    bond = BondSpec(
        bond_id="CALL-1",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2027, 1, 1),
        coupon_rate=0.06,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360,
        call_schedule=(
            CallScheduleEntry(date(2025, 1, 1), 102.0),
            CallScheduleEntry(date(2025, 7, 1), 101.0),
        ),
    )
    sched = generate_schedule(bond)
    trunc_on = truncate_schedule_at_call(bond, sched, bond.call_schedule[0])
    assert len(trunc_on) == 1
    assert trunc_on[0].principal_amount == pytest.approx(102.0)

    trunc_mid = truncate_schedule_at_call(bond, sched, bond.call_schedule[1])
    assert len(trunc_mid) == 2
    assert trunc_mid[1].accrual_end == date(2025, 7, 1)
    assert trunc_mid[1].coupon_amount == pytest.approx(3.0)
    assert trunc_mid[1].principal_amount == pytest.approx(101.0)
