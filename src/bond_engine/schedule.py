"""Backward cash-flow schedule generation for fixed, zero, amortising, and callable bonds."""

from __future__ import annotations

from datetime import date

from bond_engine.calendars import adjust_date
from bond_engine.daycount import add_months, is_last_day_of_month, year_fraction
from bond_engine.exceptions import ValidationError
from bond_engine.types import (
    BondSpec,
    BondType,
    CallScheduleEntry,
    CashFlow,
)


def _generate_unadjusted_periods(bond: BondSpec) -> list[tuple[date, date, date, date, bool]]:
    """Build (accrual_start, accrual_end, ref_start, ref_end, is_stub) backward from maturity."""
    step_months = 12 // bond.frequency.value
    eom_active = bond.eom and is_last_day_of_month(bond.maturity_date)

    # Walk backward from maturity_date using exact integer multiples to prevent month-end drift.
    boundaries: list[date] = [bond.maturity_date]
    k = 1
    anchor = bond.maturity_date
    stop_date = bond.first_coupon_date if bond.first_coupon_date is not None else bond.issue_date

    while True:
        prev_dt = add_months(anchor, -k * step_months, preserve_eom=eom_active)
        if prev_dt <= stop_date:
            break
        boundaries.append(prev_dt)
        k += 1

    boundaries.reverse()

    periods: list[tuple[date, date, date, date, bool]] = []
    if bond.first_coupon_date is not None:
        first_end = bond.first_coupon_date
        ref_start = add_months(first_end, -step_months, preserve_eom=eom_active)
        is_stub = ref_start != bond.issue_date
        periods.append((bond.issue_date, first_end, ref_start, first_end, is_stub))

        # If first_coupon_date didn't align on backward grid, fill from first_coupon_date to boundaries[0]
        if boundaries[0] > first_end:
            cur = first_end
            # Step forward to bridge if first_coupon_date was explicitly set off-grid
            if boundaries[0] != first_end:
                periods.append((cur, boundaries[0], cur, boundaries[0], True))
            start_idx = 0
        else:
            start_idx = 0
            # boundaries[0] == first_coupon_date if aligned
            if boundaries[0] <= first_end and len(boundaries) > 1:
                start_idx = 0
        for i in range(start_idx, len(boundaries) - 1):
            p_start, p_end = boundaries[i], boundaries[i + 1]
            if p_start >= first_end:
                periods.append((p_start, p_end, p_start, p_end, False))
        return periods

    # Standard backward generation: prev_dt <= issue_date < boundaries[0]
    first_end = boundaries[0]
    is_stub = prev_dt < bond.issue_date
    periods.append((bond.issue_date, first_end, prev_dt, first_end, is_stub))
    for i in range(len(boundaries) - 1):
        p_start, p_end = boundaries[i], boundaries[i + 1]
        periods.append((p_start, p_end, p_start, p_end, False))
    return periods


def generate_schedule(bond: BondSpec) -> tuple[CashFlow, ...]:
    """Generate the full chronological cash-flow schedule for a bond."""
    scale = bond.face_value / 100.0
    total_redemption = bond.redemption * scale

    if bond.bond_type == BondType.ZERO_COUPON:
        pay_dt = adjust_date(bond.maturity_date, bond.business_day_convention, bond.holidays)
        return (
            CashFlow(
                accrual_start=bond.issue_date,
                accrual_end=bond.maturity_date,
                payment_date=pay_dt,
                ref_start=bond.issue_date,
                ref_end=bond.maturity_date,
                coupon_amount=0.0,
                principal_amount=total_redemption,
                notional_start=total_redemption,
                is_stub=False,
            ),
        )

    raw_periods = _generate_unadjusted_periods(bond)

    # Map amortization entries onto period dates (splitting periods if an amortization falls mid-period).
    amort_map: dict[date, float] = {}
    for entry in bond.amortization_schedule:
        amort_map[entry.payment_date] = amort_map.get(entry.payment_date, 0.0) + entry.principal_amount * scale

    # Split any raw period that strictly contains an intermediate amortization date
    expanded_periods: list[tuple[date, date, date, date, bool, bool]] = []
    for p_start, p_end, r_start, r_end, is_stub in raw_periods:
        mid_dates = sorted(d for d in amort_map if p_start < d < p_end)
        if not mid_dates:
            expanded_periods.append((p_start, p_end, r_start, r_end, is_stub, True))
        else:
            cur = p_start
            for md in mid_dates:
                expanded_periods.append((cur, md, r_start, r_end, True, False))
                cur = md
            expanded_periods.append((cur, p_end, r_start, r_end, is_stub, True))

    flows: list[CashFlow] = []
    outstanding = total_redemption
    allocated_principal = 0.0
    n_periods = len(expanded_periods)

    for idx, (u_start, u_end, r_start, r_end, is_stub, is_regular_end) in enumerate(expanded_periods):
        pay_dt = adjust_date(u_end, bond.business_day_convention, bond.holidays)
        acc_start = (
            adjust_date(u_start, bond.business_day_convention, bond.holidays)
            if bond.accrual_adjusted and u_start != bond.issue_date
            else u_start
        )
        acc_end = pay_dt if bond.accrual_adjusted else u_end

        yf = year_fraction(
            acc_start,
            acc_end,
            bond.day_count,
            frequency=bond.frequency.value,
            ref_start=r_start,
            ref_end=r_end,
        )
        coupon_amt = outstanding * bond.coupon_rate * yf

        is_last = idx == n_periods - 1
        if is_last:
            principal_amt = max(0.0, total_redemption - allocated_principal)
        else:
            principal_amt = amort_map.get(u_end, 0.0)
            if principal_amt == 0.0 and is_regular_end and pay_dt != u_end:
                principal_amt = amort_map.get(pay_dt, 0.0)

        flows.append(
            CashFlow(
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_dt,
                ref_start=r_start,
                ref_end=r_end,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                notional_start=outstanding,
                is_stub=is_stub,
            )
        )
        allocated_principal += principal_amt
        outstanding = max(0.0, total_redemption - allocated_principal)

    if abs(allocated_principal - total_redemption) > 1e-8:
        raise ValidationError(
            f"Principal conservation failed: allocated {allocated_principal} != redemption {total_redemption}"
        )

    return tuple(flows)


def truncate_schedule_at_call(
    bond: BondSpec,
    schedule: tuple[CashFlow, ...],
    call_entry: CallScheduleEntry,
) -> tuple[CashFlow, ...]:
    """Return the cash-flow schedule assuming exercise at call_entry."""
    call_dt = call_entry.call_date
    scale = bond.face_value / 100.0
    truncated: list[CashFlow] = []

    for cf in schedule:
        if cf.accrual_end < call_dt:
            truncated.append(cf)
            continue

        if cf.accrual_end == call_dt:
            call_redemption = (cf.notional_start / scale) * (call_entry.call_price / bond.redemption) * scale
            truncated.append(
                CashFlow(
                    accrual_start=cf.accrual_start,
                    accrual_end=cf.accrual_end,
                    payment_date=adjust_date(call_dt, bond.business_day_convention, bond.holidays),
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    coupon_amount=cf.coupon_amount,
                    principal_amount=call_redemption,
                    notional_start=cf.notional_start,
                    is_stub=cf.is_stub,
                )
            )
            break

        # Call date falls strictly inside (cf.accrual_start, cf.accrual_end)
        if cf.accrual_start < call_dt < cf.accrual_end:
            yf = year_fraction(
                cf.accrual_start,
                call_dt,
                bond.day_count,
                frequency=bond.frequency.value,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
            )
            accrued_coupon = cf.notional_start * bond.coupon_rate * yf
            call_redemption = (cf.notional_start / scale) * (call_entry.call_price / bond.redemption) * scale
            truncated.append(
                CashFlow(
                    accrual_start=cf.accrual_start,
                    accrual_end=call_dt,
                    payment_date=adjust_date(call_dt, bond.business_day_convention, bond.holidays),
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    coupon_amount=accrued_coupon,
                    principal_amount=call_redemption,
                    notional_start=cf.notional_start,
                    is_stub=True,
                )
            )
            break

    return tuple(truncated)
