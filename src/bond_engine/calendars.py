"""Holiday calendars and business-day adjustment rules."""

from __future__ import annotations

from datetime import date, timedelta

from bond_engine.types import BusinessDayConvention


def is_business_day(dt: date, holidays: frozenset[date] = frozenset()) -> bool:
    """Return True if dt is Monday-Friday and not in holidays."""
    return dt.weekday() < 5 and dt not in holidays


def adjust_date(
    dt: date,
    convention: BusinessDayConvention,
    holidays: frozenset[date] = frozenset(),
) -> date:
    """Adjust a date according to the specified business-day convention."""
    if convention == BusinessDayConvention.UNADJUSTED or is_business_day(dt, holidays):
        return dt

    if convention == BusinessDayConvention.FOLLOWING:
        cur = dt + timedelta(days=1)
        while not is_business_day(cur, holidays):
            cur += timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.PRECEDING:
        cur = dt - timedelta(days=1)
        while not is_business_day(cur, holidays):
            cur -= timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        cur = dt + timedelta(days=1)
        while not is_business_day(cur, holidays):
            cur += timedelta(days=1)
        if cur.month == dt.month:
            return cur
        cur = dt - timedelta(days=1)
        while not is_business_day(cur, holidays):
            cur -= timedelta(days=1)
        return cur

    return dt
