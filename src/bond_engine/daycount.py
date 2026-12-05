"""Day-count fraction implementations for fixed-income conventions."""

from __future__ import annotations

import calendar
from datetime import date

from bond_engine.exceptions import ValidationError
from bond_engine.types import DayCountConvention


def is_leap_year(year: int) -> bool:
    """Return True if the Gregorian calendar year is a leap year."""
    return calendar.isleap(year)


def is_last_day_of_month(dt: date) -> bool:
    """Return True if dt is the last calendar day of its month."""
    return dt.day == calendar.monthrange(dt.year, dt.month)[1]


def _is_last_day_of_feb(dt: date) -> bool:
    return dt.month == 2 and is_last_day_of_month(dt)


def _thirty_360_us(start: date, end: date) -> float:
    """Compute US 30/360 (NASD / Excel basis=0) year fraction."""
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
        d2 = 30
    if _is_last_day_of_feb(start):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return days / 360.0


def _thirty_e_360(start: date, end: date) -> float:
    """Compute Eurobond 30E/360 year fraction."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return days / 360.0


def _act_act_isda(start: date, end: date) -> float:
    """Compute ISDA 2006 Section 4.16(b) Actual/Actual year fraction."""
    if start.year == end.year:
        denom = 366.0 if is_leap_year(start.year) else 365.0
        return (end - start).days / denom

    year_end_1 = date(start.year + 1, 1, 1)
    denom_1 = 366.0 if is_leap_year(start.year) else 365.0
    part_1 = (year_end_1 - start).days / denom_1

    full_years = float(end.year - start.year - 1)

    year_start_2 = date(end.year, 1, 1)
    denom_2 = 366.0 if is_leap_year(end.year) else 365.0
    part_2 = (end - year_start_2).days / denom_2

    return part_1 + full_years + part_2


def add_months(dt: date, months: int, preserve_eom: bool = False) -> date:
    """Shift a date by an integer number of months, clamping to month-end."""
    total_months = dt.year * 12 + (dt.month - 1) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    last_day = calendar.monthrange(target_year, target_month)[1]
    if preserve_eom and is_last_day_of_month(dt):
        target_day = last_day
    else:
        target_day = min(dt.day, last_day)
    return date(target_year, target_month, target_day)


def _act_act_icma(
    start: date,
    end: date,
    frequency: int,
    ref_start: date | None,
    ref_end: date | None,
) -> float:
    """Compute ICMA Actual/Actual year fraction over quasi-coupon reference periods."""
    if frequency not in (1, 2, 4, 12):
        raise ValidationError(
            f"ACT/ACT ICMA requires frequency in {{1, 2, 4, 12}}, got {frequency}"
        )
    if ref_start is None or ref_end is None:
        raise ValidationError(
            "ACT/ACT ICMA requires explicit ref_start and ref_end quasi-coupon dates."
        )
    if ref_start >= ref_end:
        raise ValidationError(
            f"ACT/ACT ICMA requires ref_start ({ref_start}) < ref_end ({ref_end})."
        )

    if start >= ref_start and end <= ref_end:
        ref_days = (ref_end - ref_start).days
        return (end - start).days / (frequency * ref_days)

    # Multi-period ICMA summation across quasi-coupon intervals
    step_months = 12 // frequency
    eom_flag = is_last_day_of_month(ref_end)
    total = 0.0
    cur_start = ref_start
    cur_end = ref_end

    # Step backward if start precedes ref_start
    while start < cur_start:
        prev_start = add_months(cur_start, -step_months, preserve_eom=eom_flag)
        cur_end = cur_start
        cur_start = prev_start

    while cur_start < end:
        ov_start = max(start, cur_start)
        ov_end = min(end, cur_end)
        if ov_end > ov_start:
            period_days = (cur_end - cur_start).days
            total += (ov_end - ov_start).days / (frequency * period_days)
        cur_start = cur_end
        cur_end = add_months(cur_end, step_months, preserve_eom=eom_flag)

    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    frequency: int = 2,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> float:
    """Calculate the year fraction between two dates under the specified convention."""
    if end < start:
        raise ValidationError(f"start date ({start}) cannot be after end date ({end}).")
    if end == start:
        return 0.0

    if convention == DayCountConvention.THIRTY_360:
        return _thirty_360_us(start, end)
    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(start, end)
    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0
    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0
    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(start, end, frequency, ref_start, ref_end)

    raise ValidationError(f"Unsupported day-count convention: {convention}")
