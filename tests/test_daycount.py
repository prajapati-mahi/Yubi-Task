"""Unit and reference tests for all six day-count conventions."""

from datetime import date
import pytest

from bond_engine.daycount import year_fraction
from bond_engine.exceptions import ValidationError
from bond_engine.types import DayCountConvention


def test_thirty_360_july_30_to_31_is_zero() -> None:
    """30/360 US from Jul 30 to Jul 31 yields zero day-count time."""
    yf = year_fraction(date(2026, 7, 30), date(2026, 7, 31), DayCountConvention.THIRTY_360)
    assert yf == 0.0


def test_thirty_360_feb_eom_and_31st_rules() -> None:
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360) == pytest.approx(30.0 / 360.0)
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_360) == pytest.approx(30.0 / 360.0)
    assert year_fraction(date(2025, 1, 31), date(2025, 2, 28), DayCountConvention.THIRTY_360) == pytest.approx(28.0 / 360.0)


def test_thirty_e_360_rules() -> None:
    # 30E/360 clamps both 31st days independently, without Feb EOM special rule
    assert year_fraction(date(2026, 7, 30), date(2026, 7, 31), DayCountConvention.THIRTY_E_360) == 0.0
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_E_360) == pytest.approx(31.0 / 360.0)


def test_act_360_and_act_365f() -> None:
    d1, d2 = date(2024, 1, 1), date(2024, 7, 1)  # 182 days (leap year)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(182.0 / 360.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == pytest.approx(182.0 / 365.0)


def test_act_act_isda_published_examples() -> None:
    # Single leap year 2024: full year equals 1.0 (366 / 366)
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA) == pytest.approx(1.0)
    # Crossing from non-leap 2019 into leap 2020: 1/365 + 30/366
    expected = (1.0 / 365.0) + (30.0 / 366.0)
    assert year_fraction(date(2019, 12, 31), date(2020, 1, 31), DayCountConvention.ACT_ACT_ISDA) == pytest.approx(expected, rel=1e-12)
    # ISDA Example bridging non-leap 2003 to leap 2004 (Nov 1, 2003 -> May 1, 2004): 61/365 + 121/366
    expected_isda = (61.0 / 365.0) + (121.0 / 366.0)
    assert year_fraction(date(2003, 11, 1), date(2004, 5, 1), DayCountConvention.ACT_ACT_ISDA) == pytest.approx(expected_isda, rel=1e-12)


def test_act_act_icma_single_and_multi_period() -> None:
    # Semiannual coupon 2024-01-01 to 2024-07-01 (182 days) -> full half-year = 0.5
    yf_full = year_fraction(
        date(2024, 1, 1),
        date(2024, 7, 1),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        ref_start=date(2024, 1, 1),
        ref_end=date(2024, 7, 1),
    )
    assert yf_full == pytest.approx(0.5)

    # Partial accrued 91 days out of 182 days semiannual = 0.25
    yf_part = year_fraction(
        date(2024, 1, 1),
        date(2024, 4, 1),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        ref_start=date(2024, 1, 1),
        ref_end=date(2024, 7, 1),
    )
    assert yf_part == pytest.approx(91.0 / (2.0 * 182.0))


def test_invalid_dates_and_missing_icma_ref_raise() -> None:
    with pytest.raises(ValidationError):
        year_fraction(date(2025, 5, 2), date(2025, 5, 1), DayCountConvention.ACT_365F)
    with pytest.raises(ValidationError):
        year_fraction(date(2025, 1, 1), date(2025, 7, 1), DayCountConvention.ACT_ACT_ICMA, frequency=2)
