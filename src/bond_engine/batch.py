"""Vectorised NumPy batch pricing and batched bracketed Newton yield solver."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

import numpy as np

from bond_engine.curves import ZeroCurve
from bond_engine.daycount import year_fraction
from bond_engine.exceptions import BondEngineError, UndefinedYieldError, ValidationError
from bond_engine.pricing import (
    compute_accrued_interest,
    extract_active_cashflows,
    solve_ytm_from_arrays,
)
from bond_engine.schedule import generate_schedule, truncate_schedule_at_call
from bond_engine.types import BondSpec, CashFlow, PricingResult


@dataclass(frozen=True, slots=True)
class BatchError:
    """Structured isolation record for an individual invalid bond in a batch."""

    index: int
    bond_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class BatchOutput:
    """Batch processing result preserving successful results and isolated errors."""

    results: tuple[PricingResult, ...]
    errors: tuple[BatchError, ...]


def _prepare_batch_rows(
    bonds: Sequence[BondSpec],
    settlement_dates: Sequence[date],
) -> tuple[
    list[tuple[int, BondSpec, date, tuple[CashFlow, ...], np.ndarray, np.ndarray, float]],
    list[BatchError],
]:
    if len(bonds) != len(settlement_dates):
        raise ValidationError(
            f"bonds length ({len(bonds)}) must match settlement_dates length ({len(settlement_dates)})."
        )

    valid_rows: list[
        tuple[int, BondSpec, date, tuple[CashFlow, ...], np.ndarray, np.ndarray, float]
    ] = []
    errors: list[BatchError] = []

    for idx, (bond, settle) in enumerate(zip(bonds, settlement_dates)):
        try:
            sched = generate_schedule(bond)
            amounts, times, _ = extract_active_cashflows(bond, settle, sched)
            if times[-1] <= 0.0:
                raise UndefinedYieldError(
                    f"Zero day-count time to maturity for bond {bond.bond_id} from {settle}."
                )
            accrued = compute_accrued_interest(bond, settle, sched)
            valid_rows.append((idx, bond, settle, sched, amounts, times, accrued))
        except BondEngineError as exc:
            errors.append(BatchError(index=idx, bond_id=bond.bond_id, reason=str(exc)))
        except Exception as exc:
            errors.append(BatchError(index=idx, bond_id=bond.bond_id, reason=str(exc)))

    return valid_rows, errors


def _pack_padded_arrays(
    valid_rows: Sequence[
        tuple[int, BondSpec, date, tuple[CashFlow, ...], np.ndarray, np.ndarray, float]
    ],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_rows = len(valid_rows)
    max_len = max(len(r[4]) for r in valid_rows)
    amounts = np.zeros((n_rows, max_len), dtype=np.float64)
    times = np.zeros((n_rows, max_len), dtype=np.float64)
    freqs = np.empty(n_rows, dtype=np.float64)
    accrued = np.empty(n_rows, dtype=np.float64)

    for i, (_, bond, _, _, row_amt, row_t, row_acc) in enumerate(valid_rows):
        k = len(row_amt)
        amounts[i, :k] = row_amt
        times[i, :k] = row_t
        freqs[i] = float(bond.frequency.value)
        accrued[i] = row_acc

    return amounts, times, freqs, accrued


def _eval_batch_arrays(
    amounts: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (dirty, dp_dy, d2p_dy2) across all rows in vectorised NumPy."""
    base = 1.0 + yields / freqs
    exponents = -freqs[:, None] * times
    disc = np.power(base[:, None], exponents)
    pv = amounts * disc
    dirty = np.sum(pv, axis=1)
    dp_dy = -np.sum(times * pv, axis=1) / base
    d2p_dy2 = np.sum(times * (times + 1.0 / freqs[:, None]) * pv, axis=1) / (base * base)
    return dirty, dp_dy, d2p_dy2


def price_batch_from_yields(
    bonds: Sequence[BondSpec],
    settlement_dates: Sequence[date],
    yields: Sequence[float],
) -> BatchOutput:
    """Vectorised batch pricing and risk metrics given per-bond yields."""
    if len(bonds) != len(yields):
        raise ValidationError(
            f"bonds length ({len(bonds)}) must match yields length ({len(yields)})."
        )

    valid_rows, errors = _prepare_batch_rows(bonds, settlement_dates)

    # Filter out invalid yields per row without stopping valid bonds
    filtered_rows = []
    filtered_yields: list[float] = []
    for row in valid_rows:
        idx, bond, _, _, _, _, _ = row
        y = yields[idx]
        if not math.isfinite(y) or (1.0 + y / float(bond.frequency.value)) <= 0.0:
            errors.append(
                BatchError(
                    index=idx,
                    bond_id=bond.bond_id,
                    reason=f"Invalid yield {y} for compounding frequency {bond.frequency.value}.",
                )
            )
            continue
        filtered_rows.append(row)
        filtered_yields.append(float(y))

    if not filtered_rows:
        return BatchOutput(results=(), errors=tuple(sorted(errors, key=lambda e: e.index)))

    amounts, times, freqs, accrued = _pack_padded_arrays(filtered_rows)
    y_arr = np.asarray(filtered_yields, dtype=np.float64)
    dirty, dp_dy, d2p_dy2 = _eval_batch_arrays(amounts, times, freqs, y_arr)

    base = 1.0 + y_arr / freqs
    clean = dirty - accrued
    mod_dur = np.where(dirty > 0.0, -dp_dy / dirty, 0.0)
    mac_dur = mod_dur * base
    convexity = np.where(dirty > 0.0, d2p_dy2 / dirty, 0.0)
    dv01 = -dp_dy * 1e-4

    results: list[PricingResult] = []
    for i, (_, bond, settle, _, _, _, _) in enumerate(filtered_rows):
        results.append(
            PricingResult(
                bond_id=bond.bond_id,
                settlement_date=settle,
                clean_price=float(clean[i]),
                dirty_price=float(dirty[i]),
                accrued_interest=float(accrued[i]),
                ytm=float(y_arr[i]),
                ytw=float(y_arr[i]) if not bond.call_schedule else None,
                worst_date=bond.maturity_date if not bond.call_schedule else None,
                macaulay_duration=float(mac_dur[i]),
                modified_duration=float(mod_dur[i]),
                convexity=float(convexity[i]),
                dv01=float(dv01[i]),
            )
        )

    return BatchOutput(
        results=tuple(results),
        errors=tuple(sorted(errors, key=lambda e: e.index)),
    )


def solve_ytm_batch(
    bonds: Sequence[BondSpec],
    settlement_dates: Sequence[date],
    prices: Sequence[float],
    *,
    price_type: str = "clean",
    tol: float = 1e-12,
    max_iter: int = 100,
) -> BatchOutput:
    """Vectorised batched bracketed Newton-Raphson YTM/YTW solver with per-bond isolation."""
    if len(bonds) != len(prices):
        raise ValidationError(
            f"bonds length ({len(bonds)}) must match prices length ({len(prices)})."
        )
    if price_type not in ("clean", "dirty"):
        raise ValidationError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")

    valid_rows, errors = _prepare_batch_rows(bonds, settlement_dates)

    # Validate target prices independently per row
    solvable_rows = []
    dirty_targets: list[float] = []
    for row in valid_rows:
        idx, bond, _, _, row_amt, row_t, row_acc = row
        p_in = prices[idx]
        if not math.isfinite(p_in):
            errors.append(BatchError(index=idx, bond_id=bond.bond_id, reason=f"Price must be finite, got {p_in}"))
            continue
        dirty_t = float(p_in) + row_acc if price_type == "clean" else float(p_in)
        floor_pv = float(np.sum(row_amt[row_t <= 0.0]))
        if dirty_t <= 0.0 or dirty_t <= floor_pv:
            errors.append(
                BatchError(
                    index=idx,
                    bond_id=bond.bond_id,
                    reason=f"Impossible dirty price {dirty_t} (must exceed {floor_pv}).",
                )
            )
            continue
        solvable_rows.append(row)
        dirty_targets.append(dirty_t)

    if not solvable_rows:
        return BatchOutput(results=(), errors=tuple(sorted(errors, key=lambda e: e.index)))

    amounts, times, freqs, accrued = _pack_padded_arrays(solvable_rows)
    targets = np.asarray(dirty_targets, dtype=np.float64)
    n_rows = len(solvable_rows)

    lo = -freqs + 0.01
    hi = np.full(n_rows, 0.5, dtype=np.float64)

    # Vectorised bracket expansion
    for _ in range(50):
        p_lo, _, _ = _eval_batch_arrays(amounts, times, freqs, lo)
        need_lo = (p_lo - targets) < 0.0
        if not np.any(need_lo):
            break
        lo = np.where(need_lo, 0.5 * (lo - freqs), lo)

    for _ in range(40):
        p_hi, _, _ = _eval_batch_arrays(amounts, times, freqs, hi)
        need_hi = ((p_hi - targets) > 0.0) & (hi < 100.0)
        if not np.any(need_hi):
            break
        hi = np.where(need_hi, np.minimum(100.0, hi * 2.0 + 0.5), hi)

    p_lo, _, _ = _eval_batch_arrays(amounts, times, freqs, lo)
    p_hi, _, _ = _eval_batch_arrays(amounts, times, freqs, hi)
    bracket_ok = ((p_lo - targets) >= 0.0) & ((p_hi - targets) <= 0.0)

    # Isolate any rows whose price cannot be bracketed
    if not np.all(bracket_ok):
        bad_indices = np.where(~bracket_ok)[0]
        for b_i in bad_indices:
            orig_idx, bond, *_ = solvable_rows[int(b_i)]
            errors.append(
                BatchError(
                    index=orig_idx,
                    bond_id=bond.bond_id,
                    reason=f"Impossible price {targets[b_i]} lies outside solvable yield domain.",
                )
            )
        keep_mask = bracket_ok
        if not np.any(keep_mask):
            return BatchOutput(results=(), errors=tuple(sorted(errors, key=lambda e: e.index)))
        solvable_rows = [r for i, r in enumerate(solvable_rows) if keep_mask[i]]
        amounts = amounts[keep_mask]
        times = times[keep_mask]
        freqs = freqs[keep_mask]
        accrued = accrued[keep_mask]
        targets = targets[keep_mask]
        lo = lo[keep_mask]
        hi = hi[keep_mask]
        n_rows = len(solvable_rows)

    y = np.clip(np.full(n_rows, 0.05, dtype=np.float64), lo + 1e-9, hi - 1e-9)
    converged = np.zeros(n_rows, dtype=bool)

    for _ in range(max_iter):
        if np.all(converged):
            break
        active = ~converged
        p_act, dp_act, _ = _eval_batch_arrays(
            amounts[active], times[active], freqs[active], y[active]
        )
        fx = p_act - targets[active]

        lo_act = np.where(fx > 0.0, y[active], lo[active])
        hi_act = np.where(fx <= 0.0, y[active], hi[active])
        lo[active] = lo_act
        hi[active] = hi_act

        done_now = (np.abs(fx) <= tol) | (np.abs(hi_act - lo_act) <= 1e-14)
        valid_deriv = (dp_act != 0.0) & np.isfinite(dp_act)
        newton_step = np.where(valid_deriv, y[active] - fx / np.where(valid_deriv, dp_act, 1.0), 0.5 * (lo_act + hi_act))
        inside = (newton_step > lo_act) & (newton_step < hi_act)
        y_next = np.where(inside, newton_step, 0.5 * (lo_act + hi_act))
        y_next = np.where(done_now, np.where(np.abs(fx) <= tol, y[active], 0.5 * (lo_act + hi_act)), y_next)

        y[active] = y_next
        conv_act = converged[active]
        conv_act = conv_act | done_now
        converged[active] = conv_act

    _, dp_dy, d2p_dy2 = _eval_batch_arrays(amounts, times, freqs, y)
    base = 1.0 + y / freqs
    mod_dur = -dp_dy / targets
    mac_dur = mod_dur * base
    convexity = d2p_dy2 / targets
    dv01 = -dp_dy * 1e-4

    results: list[PricingResult] = []
    for i, (_, bond, settle, sched, _, _, _) in enumerate(solvable_rows):
        ytm_val = float(y[i])
        ytw_val = ytm_val
        worst_dt = bond.maturity_date
        if bond.call_schedule:
            for call_entry in bond.call_schedule:
                if call_entry.call_date <= settle:
                    continue
                c_sched = truncate_schedule_at_call(bond, sched, call_entry)
                c_amt, c_t, _ = extract_active_cashflows(bond, settle, c_sched)
                if c_t[-1] <= 0.0:
                    continue
                ytc = solve_ytm_from_arrays(c_amt, c_t, float(targets[i]), bond.frequency.value)
                if ytc < ytw_val:
                    ytw_val = ytc
                    worst_dt = call_entry.call_date

        results.append(
            PricingResult(
                bond_id=bond.bond_id,
                settlement_date=settle,
                clean_price=float(targets[i] - accrued[i]),
                dirty_price=float(targets[i]),
                accrued_interest=float(accrued[i]),
                ytm=ytm_val,
                ytw=ytw_val,
                worst_date=worst_dt,
                macaulay_duration=float(mac_dur[i]),
                modified_duration=float(mod_dur[i]),
                convexity=float(convexity[i]),
                dv01=float(dv01[i]),
            )
        )

    return BatchOutput(
        results=tuple(results),
        errors=tuple(sorted(errors, key=lambda e: e.index)),
    )


def price_batch_from_curve(
    bonds: Sequence[BondSpec],
    settlement_dates: Sequence[date],
    curve: ZeroCurve,
    z_spreads: Sequence[float] | None = None,
) -> BatchOutput:
    """Vectorised curve valuation across a heterogeneous bond batch."""
    if z_spreads is not None and len(z_spreads) != len(bonds):
        raise ValidationError("z_spreads length must match bonds length.")

    valid_rows, errors = _prepare_batch_rows(bonds, settlement_dates)
    curve_rows = []
    spreads: list[float] = []
    for row in valid_rows:
        idx, bond, settle, sched, _, _, _ = row
        if settle != curve.reference_date:
            errors.append(
                BatchError(
                    index=idx,
                    bond_id=bond.bond_id,
                    reason=f"settlement_date ({settle}) != curve reference_date ({curve.reference_date}).",
                )
            )
            continue
        z = 0.0 if z_spreads is None else z_spreads[idx]
        if not math.isfinite(z):
            errors.append(BatchError(index=idx, bond_id=bond.bond_id, reason=f"Non-finite z_spread {z}."))
            continue
        curve_rows.append(row)
        spreads.append(float(z))

    if not curve_rows:
        return BatchOutput(results=(), errors=tuple(sorted(errors, key=lambda e: e.index)))

    n_rows = len(curve_rows)
    max_len = max(len(r[4]) for r in curve_rows)
    amounts = np.zeros((n_rows, max_len), dtype=np.float64)
    curve_t = np.zeros((n_rows, max_len), dtype=np.float64)

    for i, (_, bond, settle, sched, row_amt, _, _) in enumerate(curve_rows):
        active = tuple(cf for cf in sched if cf.payment_date > settle)
        k = len(active)
        amounts[i, :k] = row_amt
        curve_t[i, :k] = np.array(
            [year_fraction(settle, cf.payment_date, curve.day_count) for cf in active],
            dtype=np.float64,
        )

    z_arr = np.asarray(spreads, dtype=np.float64)[:, None]
    dfs = curve.discount_factors_array(curve_t) * np.exp(-z_arr * curve_t)
    dirty_arr = np.sum(amounts * dfs, axis=1)

    # Reuse vectorised YTM solver on the curve-implied dirty prices
    sub_bonds = [r[1] for r in curve_rows]
    sub_settles = [r[2] for r in curve_rows]
    ytm_out = solve_ytm_batch(sub_bonds, sub_settles, dirty_arr.tolist(), price_type="dirty")

    # Attach z_spread to results and remap any sub-errors back to original indices
    z_by_id = {r[1].bond_id: spreads[i] for i, r in enumerate(curve_rows)}
    final_results = tuple(
        PricingResult(
            bond_id=res.bond_id,
            settlement_date=res.settlement_date,
            clean_price=res.clean_price,
            dirty_price=res.dirty_price,
            accrued_interest=res.accrued_interest,
            ytm=res.ytm,
            ytw=res.ytw,
            worst_date=res.worst_date,
            macaulay_duration=res.macaulay_duration,
            modified_duration=res.modified_duration,
            convexity=res.convexity,
            dv01=res.dv01,
            z_spread=z_by_id[res.bond_id],
        )
        for res in ytm_out.results
    )
    for sub_err in ytm_out.errors:
        orig_idx = curve_rows[sub_err.index][0]
        errors.append(BatchError(index=orig_idx, bond_id=sub_err.bond_id, reason=sub_err.reason))

    return BatchOutput(
        results=final_results,
        errors=tuple(sorted(errors, key=lambda e: e.index)),
    )
