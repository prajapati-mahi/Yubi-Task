"""Verification tests matching Microsoft Excel's documented PRICE, YIELD, DURATION, and MDURATION examples."""

from datetime import date
import pytest

from bond_engine.pricing import price_from_yield, solve_ytm
from bond_engine.types import BondSpec, DayCountConvention, Frequency


def test_excel_price_documented_example() -> None:
    """Excel docs: =PRICE(DATE(2008,2,15), DATE(2017,11,15), 5.75%, 6.50%, 100, 2, 0) -> 94.63436162."""
    bond = BondSpec(
        bond_id="EXCEL-PRICE",
        issue_date=date(2007, 11, 15),
        maturity_date=date(2017, 11, 15),
        coupon_rate=0.0575,
        redemption=100.0,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.THIRTY_360,
    )
    res = price_from_yield(bond, settlement_date=date(2008, 2, 15), ytm=0.065)
    assert res.clean_price == pytest.approx(94.63436162, abs=1e-6)
    assert res.accrued_interest == pytest.approx(1.4375, abs=1e-10)
    assert res.dirty_price == pytest.approx(94.63436162 + 1.4375, abs=1e-6)


def test_excel_yield_documented_example() -> None:
    """Excel docs: =YIELD(DATE(2008,2,15), DATE(2016,11,15), 5.75%, 95.04287, 100, 2, 0) -> 0.065."""
    bond = BondSpec(
        bond_id="EXCEL-YIELD",
        issue_date=date(2007, 11, 15),
        maturity_date=date(2016, 11, 15),
        coupon_rate=0.0575,
        redemption=100.0,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.THIRTY_360,
    )
    res = solve_ytm(bond, settlement_date=date(2008, 2, 15), price=95.04287, price_type="clean")
    assert res.ytm == pytest.approx(0.065, abs=1e-6)


def test_excel_duration_documented_example() -> None:
    """Excel docs: =DURATION(DATE(2018,7,1), DATE(2048,1,1), 8%, 9%, 2, 1) -> 10.919145."""
    bond = BondSpec(
        bond_id="EXCEL-DURATION",
        issue_date=date(2018, 1, 1),
        maturity_date=date(2048, 1, 1),
        coupon_rate=0.08,
        redemption=100.0,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    res = price_from_yield(bond, settlement_date=date(2018, 7, 1), ytm=0.09)
    assert res.macaulay_duration == pytest.approx(10.919145, abs=1e-5)


def test_excel_mduration_documented_example() -> None:
    """Excel docs: =MDURATION(DATE(2008,1,1), DATE(2016,1,1), 8%, 9%, 2, 1) -> 5.73567."""
    bond = BondSpec(
        bond_id="EXCEL-MDURATION",
        issue_date=date(2008, 1, 1),
        maturity_date=date(2016, 1, 1),
        coupon_rate=0.08,
        redemption=100.0,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    res = price_from_yield(bond, settlement_date=date(2008, 1, 1), ytm=0.09)
    assert res.modified_duration == pytest.approx(5.73567, abs=1e-4)
