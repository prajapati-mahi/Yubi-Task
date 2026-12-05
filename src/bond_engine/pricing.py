"""Scalar bond valuation, accrued interest, YTM, YTW, risk analytics, and Z-spread."""

from __future__ import annotations

from datetime import date
import math
from typing import Callable

import numpy as np

from bond_engine.curves import ZeroCurve
from bond_engine.daycount import year_fraction
from bond_engine.exceptions import (
    ConvergenceError,
    UndefinedYieldError,
    ValidationError,
)
from bond_engine.schedule import generate_schedule, truncate_schedule_at_call
from bond_engine.types import (
    BondSpec,
    BondType,
    BusinessDayConvention,
    CashFlow,
    DayCountConvention,
    PricingResult,
)


def _validate_settlement(bond: BondSpec, settlement_date: date) -> None:
    if settlement_date < bond.issue_date:
        raise ValidationError(
            f"settlement_date ({settlement_date}) precedes issue_date ({bond.issue_date})."
        )
    if settlement_date >= bond.maturity_date:
        raise ValidationError(
            f"settlement_date ({settlement_date}) must precede maturity_date ({bond.maturity_date})."
        )


def compute_accrued_interest(
    bond: BondSpec,
    settlement_date: date,
    schedule: tuple[CashFlow, ...] | None = None,
) -> float:
    """Compute accrued interest on the active coupon period containing settlement_date."""
    _validate_settlement(bond, settlement_date)
    if bond.bond_type == BondType.ZERO_COUPON or bond.coupon_rate == 0.0:
        return 0.0

    flows = schedule if schedule is not None else generate_schedule(bond)
    for cf in flows:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            if settlement_date == cf.accrual_start:
                return 0.0
            acc_yf = year_fraction(
                cf.accrual_start,
                settlement_date,
                bond.day_count,
                frequency=bond.frequency.value,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
            )
            return cf.notional_start * bond.coupon_rate * acc_yf
    return 0.0


def extract_active_cashflows(
    bond: BondSpec,
    settlement_date: date,
    schedule: tuple[CashFlow, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[CashFlow, ...]]:
    """Return (cash_flow_amounts, times_in_years, active_flows) from settlement_date."""
    _validate_settlement(bond, settlement_date)
    flows = schedule if schedule is not None else generate_schedule(bond)
    active = tuple(cf for cf in flows if cf.payment_date > settlement_date)
    if not active:
        raise ValidationError(
            f"No cash flows remain after settlement_date {settlement_date} for bond {bond.bond_id}."
        )

    f = bond.frequency.value
    amounts = np.array([cf.total_amount for cf in active], dtype=np.float64)

    use_icma_grid = (
        bond.day_count
        in (
            DayCountConvention.THIRTY_360,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.ACT_ACT_ICMA,
        )
        and bond.bond_type in (BondType.FIXED, BondType.CALLABLE)
        and not bond.amortization_schedule
        and not bond.accrual_adjusted
        and bond.business_day_convention == BusinessDayConvention.UNADJUSTED
    )

    if use_icma_grid:
        cf0 = active[0]
        w = (
            year_fraction(
                settlement_date,
                cf0.accrual_end,
                bond.day_count,
                frequency=f,
                ref_start=cf0.ref_start,
                ref_end=cf0.ref_end,
            )
            * f
        )
        times = (w + np.arange(len(active), dtype=np.float64)) / float(f)
    else:
        times = np.array(
            [
                year_fraction(
                    settlement_date,
                    cf.payment_date,
                    bond.day_count,
                    frequency=f,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                )
                for cf in active
            ],
            dtype=np.float64,
        )

    return amounts, times, active


def _dirty_price_and_derivatives_from_arrays(
    amounts: np.ndarray,
    times: np.ndarray,
    ytm: float,
    freq: int,
) -> tuple[float, float, float]:
    """Return (dirty_price, dP/dy, d2P/dy2) using periodic compounding at frequency freq."""
    if not math.isfinite(ytm):
        raise ValidationError(f"Yield must be finite, got {ytm}")
    base = 1.0 + ytm / float(freq)
    if base <= 0.0:
        raise ValidationError(
            f"Yield {ytm} violates compounding domain (1 + y/f = {base} <= 0)."
        )

    exponents = -float(freq) * times
    disc = np.power(base, exponents)
    pv = amounts * disc
    dirty = float(np.sum(pv))
    dp_dy = float(-np.sum(times * pv) / base)
    d2p_dy2 = float(np.sum(times * (times + 1.0 / float(freq)) * pv) / (base * base))
    return dirty, dp_dy, d2p_dy2


def price_from_yield(
    bond: BondSpec,
    settlement_date: date,
    ytm: float,
    schedule: tuple[CashFlow, ...] | None = None,
) -> PricingResult:
    """Price a bond and compute analytic risk metrics given an annualized yield-to-maturity."""
    flows = schedule if schedule is not None else generate_schedule(bond)
    amounts, times, _ = extract_active_cashflows(bond, settlement_date, flows)
    if times[-1] <= 0.0:
        raise UndefinedYieldError(
            f"Zero day-count time to maturity for bond {bond.bond_id} from {settlement_date}."
        )

    freq = bond.frequency.value
    dirty, dp_dy, d2p_dy2 = _dirty_price_and_derivatives_from_arrays(amounts, times, ytm, freq)
    accrued = compute_accrued_interest(bond, settlement_date, flows)
    clean = dirty - accrued

    base = 1.0 + ytm / float(freq)
    mod_dur = -dp_dy / dirty if dirty > 0.0 else 0.0
    mac_dur = mod_dur * base
    convexity = d2p_dy2 / dirty if dirty > 0.0 else 0.0
    dv01 = -dp_dy * 1e-4

    return PricingResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        ytm=ytm,
        ytw=ytm if not bond.call_schedule else None,
        worst_date=bond.maturity_date if not bond.call_schedule else None,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )


def _bracketed_newton(
    fn_and_deriv: Callable[[float], tuple[float, float]],
    lo: float,
    hi: float,
    x0: float,
    *,
    lo_limit: float | None = None,
    hi_limit: float = 100.0,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Safeguarded bracketed Newton-Raphson for strictly decreasing smooth objectives."""
    f_lo, _ = fn_and_deriv(lo)
    expand_steps = 0
    while f_lo < 0.0 and expand_steps < 50:
        if lo_limit is not None:
            lo = 0.5 * (lo + lo_limit)
        else:
            lo = lo * 2.0 - 0.5 if lo <= 0.0 else -1.0
        f_lo, _ = fn_and_deriv(lo)
        expand_steps += 1
    if f_lo < 0.0:
        raise ValidationError("Target price exceeds solvable lower yield bound (impossible price).")

    f_hi, _ = fn_and_deriv(hi)
    expand_steps = 0
    while f_hi > 0.0 and hi < hi_limit and expand_steps < 40:
        hi = min(hi_limit, hi * 2.0 + 0.5)
        f_hi, _ = fn_and_deriv(hi)
        expand_steps += 1
    if f_hi > 0.0:
        raise ValidationError("Target price lies below minimum achievable present value (impossible price).")

    if abs(f_lo) <= tol:
        return lo
    if abs(f_hi) <= tol:
        return hi

    x = x0 if lo < x0 < hi else 0.5 * (lo + hi)
    for _ in range(max_iter):
        fx, dfx = fn_and_deriv(x)
        if abs(fx) <= tol:
            return x
        if fx > 0.0:
            lo = x
        else:
            hi = x

        if abs(hi - lo) <= 1e-14:
            return 0.5 * (lo + hi)

        if dfx != 0.0 and math.isfinite(dfx):
            x_new = x - fx / dfx
            if not (lo < x_new < hi):
                x_new = 0.5 * (lo + hi)
        else:
            x_new = 0.5 * (lo + hi)

        if abs(x_new - x) <= 1e-14 and abs(fx) <= 1e-10:
            return x_new
        x = x_new

    raise ConvergenceError(f"Bracketed Newton failed to converge within {max_iter} iterations.")


def solve_ytm_from_arrays(
    amounts: np.ndarray,
    times: np.ndarray,
    dirty_price: float,
    freq: int,
    *,
    tol: float = 1e-12,
) -> float:
    """Solve periodic-compounded YTM from active cash-flow amounts and year times."""
    if not math.isfinite(dirty_price) or dirty_price <= 0.0:
        raise ValidationError(f"Impossible price: dirty_price must be finite and > 0, got {dirty_price}")
    if times[-1] <= 0.0:
        raise UndefinedYieldError("Zero day-count time to maturity: yield is undefined.")

    floor_pv = float(np.sum(amounts[times <= 0.0]))
    if dirty_price <= floor_pv:
        raise ValidationError(
            f"Impossible price {dirty_price} <= undiscounted immediate cash flow {floor_pv}."
        )

    lo_limit = -float(freq)
    lo = -float(freq) + 0.01
    hi = 0.5

    def objective(y: float) -> tuple[float, float]:
        p, dp, _ = _dirty_price_and_derivatives_from_arrays(amounts, times, y, freq)
        return p - dirty_price, dp

    return _bracketed_newton(
        objective,
        lo=lo,
        hi=hi,
        x0=0.05,
        lo_limit=lo_limit,
        hi_limit=100.0,
        tol=tol,
    )


def solve_ytm(
    bond: BondSpec,
    settlement_date: date,
    price: float,
    *,
    price_type: str = "clean",
    schedule: tuple[CashFlow, ...] | None = None,
) -> PricingResult:
    """Solve YTM (and YTW for callable bonds) plus full risk metrics from clean or dirty price."""
    if not math.isfinite(price):
        raise ValidationError(f"Price must be finite, got {price}")

    flows = schedule if schedule is not None else generate_schedule(bond)
    accrued = compute_accrued_interest(bond, settlement_date, flows)

    if price_type == "clean":
        dirty_target = price + accrued
    elif price_type == "dirty":
        dirty_target = price
    else:
        raise ValidationError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")

    if dirty_target <= 0.0:
        raise ValidationError(
            f"Impossible price: implied dirty price {dirty_target} must be > 0."
        )

    amounts, times, _ = extract_active_cashflows(bond, settlement_date, flows)
    if times[-1] <= 0.0:
        raise UndefinedYieldError(
            f"Zero day-count time to maturity for bond {bond.bond_id} from {settlement_date}."
        )

    freq = bond.frequency.value
    ytm = solve_ytm_from_arrays(amounts, times, dirty_target, freq)
    _, dp_dy, d2p_dy2 = _dirty_price_and_derivatives_from_arrays(amounts, times, ytm, freq)

    ytw = ytm
    worst_date = bond.maturity_date
    for call_entry in bond.call_schedule:
        if call_entry.call_date <= settlement_date:
            continue
        call_flows = truncate_schedule_at_call(bond, flows, call_entry)
        c_amounts, c_times, _ = extract_active_cashflows(bond, settlement_date, call_flows)
        if c_times[-1] <= 0.0:
            continue
        ytc = solve_ytm_from_arrays(c_amounts, c_times, dirty_target, freq)
        if ytc < ytw:
            ytw = ytc
            worst_date = call_entry.call_date

    base = 1.0 + ytm / float(freq)
    mod_dur = -dp_dy / dirty_target
    mac_dur = mod_dur * base
    convexity = d2p_dy2 / dirty_target
    dv01 = -dp_dy * 1e-4

    return PricingResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        clean_price=dirty_target - accrued,
        dirty_price=dirty_target,
        accrued_interest=accrued,
        ytm=ytm,
        ytw=ytw,
        worst_date=worst_date,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )


def price_from_curve(
    bond: BondSpec,
    settlement_date: date,
    curve: ZeroCurve,
    z_spread: float = 0.0,
    schedule: tuple[CashFlow, ...] | None = None,
) -> PricingResult:
    """Price a bond by discounting cash flows on a ZeroCurve plus continuous Z-spread."""
    if not math.isfinite(z_spread):
        raise ValidationError(f"z_spread must be finite, got {z_spread}")
    if curve.reference_date != settlement_date:
        raise ValidationError(
            f"Curve reference_date ({curve.reference_date}) must match settlement_date ({settlement_date})."
        )

    flows = schedule if schedule is not None else generate_schedule(bond)
    amounts, _, active = extract_active_cashflows(bond, settlement_date, flows)
    curve_times = np.array(
        [year_fraction(settlement_date, cf.payment_date, curve.day_count) for cf in active],
        dtype=np.float64,
    )
    dfs = curve.discount_factors_array(curve_times) * np.exp(-z_spread * curve_times)
    dirty = float(np.sum(amounts * dfs))
    accrued = compute_accrued_interest(bond, settlement_date, flows)

    # Solve implied YTM/YTW and analytic risk at the curve-implied dirty price when positive time remains
    solved = solve_ytm(bond, settlement_date, dirty, price_type="dirty", schedule=flows)
    return PricingResult(
        bond_id=solved.bond_id,
        settlement_date=solved.settlement_date,
        clean_price=dirty - accrued,
        dirty_price=dirty,
        accrued_interest=accrued,
        ytm=solved.ytm,
        ytw=solved.ytw,
        worst_date=solved.worst_date,
        macaulay_duration=solved.macaulay_duration,
        modified_duration=solved.modified_duration,
        convexity=solved.convexity,
        dv01=solved.dv01,
        z_spread=z_spread,
    )


def solve_z_spread(
    bond: BondSpec,
    settlement_date: date,
    curve: ZeroCurve,
    price: float,
    *,
    price_type: str = "clean",
    schedule: tuple[CashFlow, ...] | None = None,
) -> float:
    """Solve constant continuous Z-spread (decimal) matching target clean or dirty price."""
    if not math.isfinite(price):
        raise ValidationError(f"Price must be finite, got {price}")
    if curve.reference_date != settlement_date:
        raise ValidationError(
            f"Curve reference_date ({curve.reference_date}) must match settlement_date ({settlement_date})."
        )

    flows = schedule if schedule is not None else generate_schedule(bond)
    accrued = compute_accrued_interest(bond, settlement_date, flows)
    dirty_target = price + accrued if price_type == "clean" else price
    if dirty_target <= 0.0:
        raise ValidationError(f"Impossible dirty price {dirty_target} <= 0.")

    amounts, _, active = extract_active_cashflows(bond, settlement_date, flows)
    curve_times = np.array(
        [year_fraction(settlement_date, cf.payment_date, curve.day_count) for cf in active],
        dtype=np.float64,
    )
    if curve_times[-1] <= 0.0:
        raise UndefinedYieldError("Zero day-count time to maturity: Z-spread is undefined.")

    base_dfs = curve.discount_factors_array(curve_times)
    pv_base = amounts * base_dfs

    min_z = -min(5.0, 500.0 / float(curve_times[-1]))

    def objective(z: float) -> tuple[float, float]:
        ez = np.exp(-z * curve_times)
        weighted = pv_base * ez
        p = float(np.sum(weighted))
        dp_dz = float(-np.sum(curve_times * weighted))
        return p - dirty_target, dp_dz

    return _bracketed_newton(
        objective,
        lo=-0.5,
        hi=0.5,
        x0=0.01,
        lo_limit=min_z,
        hi_limit=50.0,
        tol=1e-12,
    )
