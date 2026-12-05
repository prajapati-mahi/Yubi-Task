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


@dataclass(frozen=True, slots=True)
class PreparedBatch:
    """Pre-packed contiguous (N, M) cash-flow tensors for high-throughput tick re-pricing."""

    orig_indices: tuple[int, ...]
    bonds: tuple[BondSpec, ...]
    settlement_dates: tuple[date, ...]
    schedules: tuple[tuple[CashFlow, ...], ...]
    amounts: np.ndarray
    times: np.ndarray
    freqs: np.ndarray
    accrued: np.ndarray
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


def prepare_batch(
    bonds: Sequence[BondSpec],
    settlement_dates: Sequence[date],
) -> PreparedBatch:
    """Validate and compile a heterogeneous portfolio into contiguous NumPy (N, M) tensors."""
    valid_rows, errors = _prepare_batch_rows(bonds, settlement_dates)
    if not valid_rows:
        return PreparedBatch(
            orig_indices=(),
            bonds=(),
            settlement_dates=(),
            schedules=(),
            amounts=np.empty((0, 0), dtype=np.float64),
            times=np.empty((0, 0), dtype=np.float64),
            freqs=np.empty(0, dtype=np.float64),
            accrued=np.empty(0, dtype=np.float64),
            errors=tuple(sorted(errors, key=lambda e: e.index)),
        )

    amounts, times, freqs, accrued = _pack_padded_arrays(valid_rows)
    return PreparedBatch(
        orig_indices=tuple(r[0] for r in valid_rows),
        bonds=tuple(r[1] for r in valid_rows),
        settlement_dates=tuple(r[2] for r in valid_rows),
        schedules=tuple(r[3] for r in valid_rows),
        amounts=amounts,
        times=times,
        freqs=freqs,
        accrued=accrued,
        errors=tuple(sorted(errors, key=lambda e: e.index)),
    )


def _eval_batch_arrays(
    amounts: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (dirty, dp_dy, d2p_dy2) across all rows using SIMD exp(log) discounting."""
    base = 1.0 + yields / freqs
    neg_f_log_base = -freqs * np.log(base)
    pv = amounts * np.exp(neg_f_log_base[:, None] * times)
    dirty = np.sum(pv, axis=1)
    t_pv = times * pv
    sum_t_pv = np.sum(t_pv, axis=1)
    dp_dy = -sum_t_pv / base
    d2p_dy2 = (np.sum(times * t_pv, axis=1) + sum_t_pv / freqs) / (base * base)
    return dirty, dp_dy, d2p_dy2


def _eval_batch_price_only(
    amounts: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate (dirty, dp_dy) only for faster Newton iterations."""
    base = 1.0 + yields / freqs
    pv = amounts * np.exp((-freqs * np.log(base))[:, None] * times)
    dirty = np.sum(pv, axis=1)
    dp_dy = -np.sum(times * pv, axis=1) / base
    return dirty, dp_dy


def price_prepared_arrays(
    prepared: PreparedBatch,
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure vectorised pricing kernel returning (clean, dirty, mac_dur, mod_dur, conv, dv01)."""
    y_arr = np.asarray(yields, dtype=np.float64)
    dirty, dp_dy, d2p_dy2 = _eval_batch_arrays(
        prepared.amounts, prepared.times, prepared.freqs, y_arr
    )
    base = 1.0 + y_arr / prepared.freqs
    clean = dirty - prepared.accrued
    mod_dur = np.where(dirty > 0.0, -dp_dy / dirty, 0.0)
    mac_dur = mod_dur * base
    convexity = np.where(dirty > 0.0, d2p_dy2 / dirty, 0.0)
    dv01 = -dp_dy * 1e-4
    return clean, dirty, mac_dur, mod_dur, convexity, dv01


def solve_ytm_prepared_arrays(
    prepared: PreparedBatch,
    prices: np.ndarray,
    *,
    price_type: str = "clean",
    tol: float = 1e-12,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure vectorised YTM kernel returning (ytm, clean, dirty, mac_dur, mod_dur, conv, dv01)."""
    p_arr = np.asarray(prices, dtype=np.float64)
    targets = p_arr + prepared.accrued if price_type == "clean" else p_arr
    n_rows = len(targets)
    amounts, times, freqs = prepared.amounts, prepared.times, prepared.freqs

    lo = -freqs + 0.01
    hi = np.full(n_rows, 0.5, dtype=np.float64)

    p_lo, _ = _eval_batch_price_only(amounts, times, freqs, lo)
    need_lo = (p_lo - targets) < 0.0
    if np.any(need_lo):
        idx_lo = np.where(need_lo)[0]
        for _ in range(50):
            lo[idx_lo] = 0.5 * (lo[idx_lo] - freqs[idx_lo])
            p_sub, _ = _eval_batch_price_only(amounts[idx_lo], times[idx_lo], freqs[idx_lo], lo[idx_lo])
            still = (p_sub - targets[idx_lo]) < 0.0
            if not np.any(still):
                break
            idx_lo = idx_lo[still]

    p_hi, _ = _eval_batch_price_only(amounts, times, freqs, hi)
    need_hi = ((p_hi - targets) > 0.0) & (hi < 100.0)
    if np.any(need_hi):
        idx_hi = np.where(need_hi)[0]
        for _ in range(40):
            hi[idx_hi] = np.minimum(100.0, hi[idx_hi] * 2.0 + 0.5)
            p_sub, _ = _eval_batch_price_only(amounts[idx_hi], times[idx_hi], freqs[idx_hi], hi[idx_hi])
            still = ((p_sub - targets[idx_hi]) > 0.0) & (hi[idx_hi] < 100.0)
            if not np.any(still):
                break
            idx_hi = idx_hi[still]

    y = np.clip(np.full(n_rows, 0.05, dtype=np.float64), lo + 1e-9, hi - 1e-9)
    converged = np.zeros(n_rows, dtype=bool)

    for _ in range(max_iter):
        active_idx = np.flatnonzero(~converged)
        if active_idx.size == 0:
            break

        if active_idx.size == n_rows:
            p_act, dp_act = _eval_batch_price_only(amounts, times, freqs, y)
            fx = p_act - targets
            lo = np.where(fx > 0.0, y, lo)
            hi = np.where(fx <= 0.0, y, hi)
            done = (np.abs(fx) <= tol) | (np.abs(hi - lo) <= 1e-14)
            valid_d = (dp_act != 0.0) & np.isfinite(dp_act)
            step = np.where(valid_d, y - fx / np.where(valid_d, dp_act, 1.0), 0.5 * (lo + hi))
            inside = (step > lo) & (step < hi)
            y_next = np.where(inside, step, 0.5 * (lo + hi))
            y = np.where(done, np.where(np.abs(fx) <= tol, y, 0.5 * (lo + hi)), y_next)
            converged |= done
        else:
            p_act, dp_act = _eval_batch_price_only(
                amounts[active_idx], times[active_idx], freqs[active_idx], y[active_idx]
            )
            fx = p_act - targets[active_idx]
            lo_a = np.where(fx > 0.0, y[active_idx], lo[active_idx])
            hi_a = np.where(fx <= 0.0, y[active_idx], hi[active_idx])
            lo[active_idx] = lo_a
            hi[active_idx] = hi_a
            done = (np.abs(fx) <= tol) | (np.abs(hi_a - lo_a) <= 1e-14)
            valid_d = (dp_act != 0.0) & np.isfinite(dp_act)
            step = np.where(valid_d, y[active_idx] - fx / np.where(valid_d, dp_act, 1.0), 0.5 * (lo_a + hi_a))
            inside = (step > lo_a) & (step < hi_a)
            y_next = np.where(inside, step, 0.5 * (lo_a + hi_a))
            y[active_idx] = np.where(done, np.where(np.abs(fx) <= tol, y[active_idx], 0.5 * (lo_a + hi_a)), y_next)
            converged[active_idx] = done

    _, dp_dy, d2p_dy2 = _eval_batch_arrays(amounts, times, freqs, y)
    base = 1.0 + y / freqs
    clean = targets - prepared.accrued
    mod_dur = -dp_dy / targets
    mac_dur = mod_dur * base
    convexity = d2p_dy2 / targets
    dv01 = -dp_dy * 1e-4
    return y, clean, targets, mac_dur, mod_dur, convexity, dv01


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

    results = tuple(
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
        for i, (_, bond, settle, _, _, _, _) in enumerate(filtered_rows)
    )

    return BatchOutput(
        results=results,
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

    p_lo, _ = _eval_batch_price_only(amounts, times, freqs, lo)
    need_lo = (p_lo - targets) < 0.0
    if np.any(need_lo):
        idx_lo = np.where(need_lo)[0]
        for _ in range(50):
            lo[idx_lo] = 0.5 * (lo[idx_lo] - freqs[idx_lo])
            p_sub, _ = _eval_batch_price_only(amounts[idx_lo], times[idx_lo], freqs[idx_lo], lo[idx_lo])
            still = (p_sub - targets[idx_lo]) < 0.0
            if not np.any(still):
                break
            idx_lo = idx_lo[still]

    p_hi, _ = _eval_batch_price_only(amounts, times, freqs, hi)
    need_hi = ((p_hi - targets) > 0.0) & (hi < 100.0)
    if np.any(need_hi):
        idx_hi = np.where(need_hi)[0]
        for _ in range(40):
            hi[idx_hi] = np.minimum(100.0, hi[idx_hi] * 2.0 + 0.5)
            p_sub, _ = _eval_batch_price_only(amounts[idx_hi], times[idx_hi], freqs[idx_hi], hi[idx_hi])
            still = ((p_sub - targets[idx_hi]) > 0.0) & (hi[idx_hi] < 100.0)
            if not np.any(still):
                break
            idx_hi = idx_hi[still]

    p_lo_chk, _ = _eval_batch_price_only(amounts, times, freqs, lo)
    p_hi_chk, _ = _eval_batch_price_only(amounts, times, freqs, hi)
    bracket_ok = ((p_lo_chk - targets) >= 0.0) & ((p_hi_chk - targets) <= 0.0)

    if not np.all(bracket_ok):
        for b_i in np.where(~bracket_ok)[0]:
            orig_idx, bond, *_ = solvable_rows[int(b_i)]
            errors.append(
                BatchError(
                    index=orig_idx,
                    bond_id=bond.bond_id,
                    reason=f"Impossible price {targets[b_i]} lies outside solvable yield domain.",
                )
            )
        if not np.any(bracket_ok):
            return BatchOutput(results=(), errors=tuple(sorted(errors, key=lambda e: e.index)))
        solvable_rows = [r for i, r in enumerate(solvable_rows) if bracket_ok[i]]
        amounts = amounts[bracket_ok]
        times = times[bracket_ok]
        freqs = freqs[bracket_ok]
        accrued = accrued[bracket_ok]
        targets = targets[bracket_ok]
        lo = lo[bracket_ok]
        hi = hi[bracket_ok]
        n_rows = len(solvable_rows)

    prepared = PreparedBatch(
        orig_indices=tuple(r[0] for r in solvable_rows),
        bonds=tuple(r[1] for r in solvable_rows),
        settlement_dates=tuple(r[2] for r in solvable_rows),
        schedules=tuple(r[3] for r in solvable_rows),
        amounts=amounts,
        times=times,
        freqs=freqs,
        accrued=accrued,
        errors=(),
    )
    y, clean, dirty, mac_dur, mod_dur, convexity, dv01 = solve_ytm_prepared_arrays(
        prepared, targets, price_type="dirty", tol=tol, max_iter=max_iter
    )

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
                ytc = solve_ytm_from_arrays(c_amt, c_t, float(dirty[i]), bond.frequency.value)
                if ytc < ytw_val:
                    ytw_val = ytc
                    worst_dt = call_entry.call_date

        results.append(
            PricingResult(
                bond_id=bond.bond_id,
                settlement_date=settle,
                clean_price=float(clean[i]),
                dirty_price=float(dirty[i]),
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

    sub_bonds = [r[1] for r in curve_rows]
    sub_settles = [r[2] for r in curve_rows]
    ytm_out = solve_ytm_batch(sub_bonds, sub_settles, dirty_arr.tolist(), price_type="dirty")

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
