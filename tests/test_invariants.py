"""Property and invariant tests across seeded random bond portfolios."""

from datetime import date, timedelta
import numpy as np
import pytest

from bond_engine.batch import price_batch_from_yields, solve_ytm_batch
from bond_engine.curves import ZeroCurve
from bond_engine.pricing import price_from_curve, price_from_yield, solve_ytm, solve_z_spread
from bond_engine.schedule import generate_schedule
from bond_engine.types import (
    AmortizationEntry,
    BondSpec,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
)


def _seeded_random_bonds(seed: int = 42, count: int = 40) -> list[tuple[BondSpec, date, float]]:
    rng = np.random.default_rng(seed)
    day_counts = list(DayCountConvention)
    freqs = [Frequency.ANNUAL, Frequency.SEMIANNUAL, Frequency.QUARTERLY]
    bdcs = [
        BusinessDayConvention.UNADJUSTED,
        BusinessDayConvention.FOLLOWING,
        BusinessDayConvention.MODIFIED_FOLLOWING,
        BusinessDayConvention.PRECEDING,
    ]
    base_issue = date(2022, 1, 15)
    samples: list[tuple[BondSpec, date, float]] = []

    for i in range(count):
        dc = day_counts[int(rng.integers(0, len(day_counts)))]
        freq = freqs[int(rng.integers(0, len(freqs)))]
        bdc = bdcs[int(rng.integers(0, len(bdcs)))]
        eom = bool(rng.integers(0, 2))
        issue = base_issue + timedelta(days=int(rng.integers(0, 365)))
        if eom and issue.month != 2:
            issue = date(issue.year, issue.month, 28)
        years = int(rng.integers(2, 16))
        maturity = date(issue.year + years, issue.month, issue.day)
        is_zero = (i % 7 == 0)
        coupon = 0.0 if is_zero else float(np.round(rng.uniform(0.015, 0.095), 4))
        b_type = BondType.ZERO_COUPON if is_zero else BondType.FIXED
        settle = issue + timedelta(days=int(rng.integers(0, 300)))
        ytm = float(np.round(rng.uniform(0.005, 0.12), 5))
        bond = BondSpec(
            bond_id=f"RND-{i:03d}",
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=coupon,
            frequency=freq,
            day_count=dc,
            business_day_convention=bdc,
            eom=eom,
            bond_type=b_type,
        )
        samples.append((bond, settle, ytm))
    return samples


def test_invariant_price_strictly_decreasing_and_convex_in_yield() -> None:
    rng = np.random.default_rng(123)
    for bond, settle, y_mid in _seeded_random_bonds(seed=7, count=30):
        y1 = max(0.001, y_mid - 0.015)
        y2 = y_mid + 0.015
        lam = float(rng.uniform(0.2, 0.8))
        y_conv = lam * y1 + (1.0 - lam) * y2

        p1 = price_from_yield(bond, settle, y1).dirty_price
        p2 = price_from_yield(bond, settle, y2).dirty_price
        p_mid = price_from_yield(bond, settle, y_conv).dirty_price

        assert p1 > p2
        assert p_mid < lam * p1 + (1.0 - lam) * p2


def test_invariant_round_trip_yield_and_z_spread() -> None:
    for bond, settle, y_true in _seeded_random_bonds(seed=11, count=25):
        priced = price_from_yield(bond, settle, y_true)
        solved_clean = solve_ytm(bond, settle, priced.clean_price, price_type="clean")
        solved_dirty = solve_ytm(bond, settle, priced.dirty_price, price_type="dirty")
        assert solved_clean.ytm == pytest.approx(y_true, abs=1e-10)
        assert solved_dirty.ytm == pytest.approx(y_true, abs=1e-10)

        curve = ZeroCurve.from_zero_rates(
            reference_date=settle,
            tenors=(0.5, 2.0, 5.0, 15.0),
            zero_rates=(0.035, 0.04, 0.045, 0.05),
        )
        z_true = 0.008
        c_priced = price_from_curve(bond, settle, curve, z_spread=z_true)
        z_rec = solve_z_spread(bond, settle, curve, c_priced.clean_price, price_type="clean")
        assert z_rec == pytest.approx(z_true, abs=1e-10)


def test_invariant_analytic_vs_finite_difference_risk() -> None:
    eps = 1e-6
    eps_c = 1e-4
    for bond, settle, y in _seeded_random_bonds(seed=99, count=25):
        res = price_from_yield(bond, settle, y)
        p_up = price_from_yield(bond, settle, y + eps).dirty_price
        p_dn = price_from_yield(bond, settle, y - eps).dirty_price
        p0 = res.dirty_price

        p_up_c = price_from_yield(bond, settle, y + eps_c).dirty_price
        p_dn_c = price_from_yield(bond, settle, y - eps_c).dirty_price

        fd_mod_dur = -(p_up - p_dn) / (2.0 * eps * p0)
        fd_convexity = (p_up_c - 2.0 * p0 + p_dn_c) / (eps_c * eps_c * p0)
        fd_dv01 = -(p_up - p_dn) / (2.0 * eps) * 1e-4

        assert res.modified_duration == pytest.approx(fd_mod_dur, rel=1e-6)
        assert res.convexity == pytest.approx(fd_convexity, rel=1e-6)
        assert res.dv01 == pytest.approx(fd_dv01, rel=1e-6)


def test_invariant_principal_conservation_amortising() -> None:
    rng = np.random.default_rng(2026)
    for k in range(15):
        face = float(rng.choice([100.0, 1000.0, 5000.0]))
        red = float(rng.choice([100.0, 102.0]))
        p1 = float(np.round(rng.uniform(10.0, 35.0), 4))
        p2 = float(np.round(rng.uniform(10.0, 35.0), 4))
        bond = BondSpec(
            bond_id=f"AMORT-{k}",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2028, 1, 1),
            coupon_rate=0.06,
            face_value=face,
            redemption=red,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.THIRTY_360,
            bond_type=BondType.AMORTISING,
            amortization_schedule=(
                AmortizationEntry(date(2025, 1, 1), p1),
                AmortizationEntry(date(2026, 7, 15), p2),  # off-coupon intermediate date
            ),
        )
        sched = generate_schedule(bond)
        total_principal = sum(cf.principal_amount for cf in sched)
        assert total_principal == pytest.approx(red * (face / 100.0), rel=1e-12)


def test_invariant_batch_equals_scalar_and_deterministic() -> None:
    samples = _seeded_random_bonds(seed=314, count=30)
    bonds = [s[0] for s in samples]
    settles = [s[1] for s in samples]
    yields = [s[2] for s in samples]

    b1 = price_batch_from_yields(bonds, settles, yields)
    b2 = price_batch_from_yields(bonds, settles, yields)
    assert len(b1.errors) == 0
    assert b1 == b2

    for i, (bond, settle, y) in enumerate(samples):
        scalar = price_from_yield(bond, settle, y)
        batched = b1.results[i]
        assert batched.clean_price == pytest.approx(scalar.clean_price, abs=1e-11)
        assert batched.dirty_price == pytest.approx(scalar.dirty_price, abs=1e-11)
        assert batched.modified_duration == pytest.approx(scalar.modified_duration, abs=1e-11)
        assert batched.convexity == pytest.approx(scalar.convexity, abs=1e-11)
        assert batched.dv01 == pytest.approx(scalar.dv01, abs=1e-11)

    prices = [r.clean_price for r in b1.results]
    solved = solve_ytm_batch(bonds, settles, prices, price_type="clean")
    assert len(solved.errors) == 0
    for i, y in enumerate(yields):
        assert solved.results[i].ytm == pytest.approx(y, abs=1e-11)
