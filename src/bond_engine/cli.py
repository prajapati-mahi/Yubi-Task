"""Deterministic CLI for bond pricing, curve analytics, demand elasticity, and benchmarking."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any

from bond_engine.batch import BatchError, price_batch_from_curve, price_batch_from_yields, solve_ytm_batch
from bond_engine.benchmark import run_benchmark
from bond_engine.curves import ZeroCurve
from bond_engine.elasticity import estimate_price_elasticity
from bond_engine.exceptions import BondEngineError, ValidationError
from bond_engine.pricing import solve_z_spread
from bond_engine.types import (
    AmortizationEntry,
    BondSpec,
    BondType,
    BusinessDayConvention,
    CallScheduleEntry,
    DayCountConvention,
    ElasticityResult,
    Frequency,
    PricingResult,
)


_FREQ_MAP: dict[Any, Frequency] = {
    1: Frequency.ANNUAL,
    "1": Frequency.ANNUAL,
    "ANNUAL": Frequency.ANNUAL,
    2: Frequency.SEMIANNUAL,
    "2": Frequency.SEMIANNUAL,
    "SEMIANNUAL": Frequency.SEMIANNUAL,
    4: Frequency.QUARTERLY,
    "4": Frequency.QUARTERLY,
    "QUARTERLY": Frequency.QUARTERLY,
    12: Frequency.MONTHLY,
    "12": Frequency.MONTHLY,
    "MONTHLY": Frequency.MONTHLY,
}


def _round_float(val: float | None, precision: int) -> float | None:
    if val is None:
        return None
    if not math.isfinite(val):
        return None
    rounded = round(float(val), precision)
    return 0.0 if rounded == 0.0 else rounded


def _parse_date(val: Any, field_name: str) -> date:
    if isinstance(val, date):
        return val
    if not isinstance(val, str) or not val.strip():
        raise ValidationError(f"Missing or invalid date for {field_name}: {val!r}")
    try:
        return date.fromisoformat(val.strip())
    except ValueError as exc:
        raise ValidationError(f"Invalid ISO date for {field_name}: {val!r}") from exc


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return bool(val)


def _parse_bond_record(
    raw: dict[str, Any],
    default_settle: date | None = None,
) -> tuple[BondSpec, date, dict[str, Any]]:
    bond_id = str(raw.get("bond_id", "")).strip()
    issue_date = _parse_date(raw.get("issue_date"), "issue_date")
    maturity_date = _parse_date(raw.get("maturity_date"), "maturity_date")
    settle_raw = raw.get("settlement_date", default_settle)
    settlement_date = _parse_date(settle_raw, "settlement_date")

    try:
        coupon_rate = float(raw["coupon_rate"])
        face_value = float(raw.get("face_value", 100.0) or 100.0)
        redemption = float(raw.get("redemption", 100.0) or 100.0)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError(f"Invalid numeric term-sheet field: {exc}") from exc

    freq_raw = raw.get("frequency", 2)
    freq_key = freq_raw.strip().upper() if isinstance(freq_raw, str) else freq_raw
    if freq_key not in _FREQ_MAP:
        raise ValidationError(f"Unsupported frequency: {freq_raw!r}")
    frequency = _FREQ_MAP[freq_key]

    dc_raw = str(raw.get("day_count", "30/360")).strip()
    try:
        day_count = DayCountConvention(dc_raw)
    except ValueError as exc:
        raise ValidationError(f"Unsupported day_count: {dc_raw!r}") from exc

    bdc_raw = str(raw.get("business_day_convention", "UNADJUSTED")).strip().upper()
    try:
        bdc = BusinessDayConvention(bdc_raw)
    except ValueError as exc:
        raise ValidationError(f"Unsupported business_day_convention: {bdc_raw!r}") from exc

    btype_raw = str(raw.get("bond_type", "FIXED")).strip().upper()
    try:
        bond_type = BondType(btype_raw)
    except ValueError as exc:
        raise ValidationError(f"Unsupported bond_type: {btype_raw!r}") from exc

    eom = _parse_bool(raw.get("eom", False))
    first_cpn = raw.get("first_coupon_date")
    first_coupon_date = _parse_date(first_cpn, "first_coupon_date") if first_cpn else None

    holidays_raw = raw.get("holidays", [])
    if isinstance(holidays_raw, str):
        holidays_list = [h.strip() for h in holidays_raw.split(";") if h.strip()]
    else:
        holidays_list = list(holidays_raw or [])
    holidays = frozenset(_parse_date(h, "holiday") for h in holidays_list)

    amort_raw = raw.get("amortization_schedule", [])
    if isinstance(amort_raw, str) and amort_raw.strip():
        amort_raw = json.loads(amort_raw)
    amort_entries = tuple(
        AmortizationEntry(_parse_date(a["payment_date"], "amortization.payment_date"), float(a["principal_amount"]))
        for a in (amort_raw or [])
    )

    call_raw = raw.get("call_schedule", [])
    if isinstance(call_raw, str) and call_raw.strip():
        call_raw = json.loads(call_raw)
    call_entries = tuple(
        CallScheduleEntry(_parse_date(c["call_date"], "call.call_date"), float(c["call_price"]))
        for c in (call_raw or [])
    )

    spec = BondSpec(
        bond_id=bond_id,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        face_value=face_value,
        redemption=redemption,
        frequency=frequency,
        day_count=day_count,
        business_day_convention=bdc,
        eom=eom,
        bond_type=bond_type,
        holidays=holidays,
        first_coupon_date=first_coupon_date,
        amortization_schedule=amort_entries,
        call_schedule=call_entries,
    )

    quote_info: dict[str, Any] = {}
    for k in ("yield", "clean_price", "dirty_price", "z_spread"):
        val = raw.get(k)
        if val is not None and str(val).strip() != "":
            quote_info[k] = float(val)

    return spec, settlement_date, quote_info


def _load_records(input_path: Path) -> tuple[list[dict[str, Any]], date | None, bool]:
    suffix = input_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload, None, False
        default_settle = _parse_date(payload["settlement_date"], "settlement_date") if payload.get("settlement_date") else None
        synthetic = bool(payload.get("synthetic", False))
        return list(payload.get("bonds", [])), default_settle, synthetic

    if suffix == ".csv":
        lines = [ln for ln in input_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        synthetic = any("SYNTHETIC" in ln.upper() for ln in lines[:3] if ln.lstrip().startswith("#"))
        data_lines = [ln for ln in lines if not ln.lstrip().startswith("#")]
        reader = csv.DictReader(data_lines)
        return list(reader), None, synthetic

    raise ValidationError(f"Unsupported input file extension {suffix!r}; expected .json or .csv.")


def _load_curve(curve_path: Path) -> ZeroCurve:
    payload = json.loads(curve_path.read_text(encoding="utf-8"))
    ref_date = _parse_date(payload["reference_date"], "reference_date")
    dc = DayCountConvention(payload.get("day_count", "ACT/365F"))
    tenors = [float(t) for t in payload["tenors"]]
    if "discount_factors" in payload:
        dfs = [float(d) for d in payload["discount_factors"]]
        return ZeroCurve(reference_date=ref_date, tenors=tuple(tenors), discount_factors=tuple(dfs), day_count=dc)
    if "zero_rates" in payload:
        comp = payload.get("compounding", "continuous")
        return ZeroCurve.from_zero_rates(
            reference_date=ref_date,
            tenors=tenors,
            zero_rates=[float(r) for r in payload["zero_rates"]],
            compounding=comp,
            day_count=dc,
        )
    raise ValidationError("Curve JSON must provide either 'discount_factors' or 'zero_rates'.")


def _load_and_estimate_elasticity(demand_path: Path) -> tuple[ElasticityResult, bool]:
    suffix = demand_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(demand_path.read_text(encoding="utf-8"))
        synthetic = bool(payload.get("synthetic", False))
        prices = payload["prices"]
        quantities = payload["quantities"]
        controls = payload.get("controls")
        seed = int(payload.get("seed", 42))
    elif suffix == ".csv":
        lines = [ln for ln in demand_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        synthetic = any("SYNTHETIC" in ln.upper() for ln in lines[:3] if ln.lstrip().startswith("#"))
        data_lines = [ln for ln in lines if not ln.lstrip().startswith("#")]
        rows = list(csv.DictReader(data_lines))
        if not rows:
            raise ValidationError("Demand CSV contains no rows.")
        control_cols = [c for c in rows[0].keys() if c not in ("price", "quantity")]
        prices = [float(r["price"]) for r in rows]
        quantities = [float(r["quantity"]) for r in rows]
        controls = [[float(r[c]) for c in control_cols] for r in rows] if control_cols else None
        seed = 42
    else:
        raise ValidationError(f"Unsupported demand file format {suffix!r}")

    res = estimate_price_elasticity(prices, quantities, controls, seed=seed)
    return res, synthetic


def _serialize_result(res: PricingResult, precision: int) -> dict[str, Any]:
    return {
        "accrued_interest": _round_float(res.accrued_interest, precision),
        "bond_id": res.bond_id,
        "clean_price": _round_float(res.clean_price, precision),
        "convexity": _round_float(res.convexity, precision),
        "dirty_price": _round_float(res.dirty_price, precision),
        "dv01": _round_float(res.dv01, precision),
        "macaulay_duration": _round_float(res.macaulay_duration, precision),
        "modified_duration": _round_float(res.modified_duration, precision),
        "settlement_date": res.settlement_date.isoformat(),
        "worst_date": res.worst_date.isoformat() if res.worst_date else None,
        "ytm": _round_float(res.ytm, precision),
        "ytw": _round_float(res.ytw, precision),
        "z_spread": _round_float(res.z_spread, precision),
    }


def _serialize_elasticity(res: ElasticityResult, precision: int) -> dict[str, Any]:
    raw = asdict(res)
    for k in (
        "elasticity",
        "intercept",
        "ci_95_low",
        "ci_95_high",
        "bootstrap_std_error",
        "train_r2",
        "holdout_r2",
        "holdout_rmse_log",
        "holdout_mae_log",
        "holdout_mape_qty",
    ):
        raw[k] = _round_float(raw[k], precision)
    raw["control_coefficients"] = [_round_float(v, precision) for v in res.control_coefficients]
    return raw


def _print_table(results: list[PricingResult], errors: list[BatchError], synthetic: bool) -> None:
    if synthetic:
        print("[SYNTHETIC DATA] Valuation summary (not live market quotes)")
    header = (
        f"{'BOND_ID':<16} {'SETTLE':<10} {'CLEAN':>10} {'DIRTY':>10} {'ACCR':>8} "
        f"{'YTM(%)':>8} {'YTW(%)':>8} {'MAC_D':>7} {'MOD_D':>7} {'CONV':>8} {'DV01':>8} {'Z(bps)':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        ytm_s = f"{r.ytm * 100:.4f}" if r.ytm is not None else "-"
        ytw_s = f"{r.ytw * 100:.4f}" if r.ytw is not None else "-"
        mac_s = f"{r.macaulay_duration:.4f}" if r.macaulay_duration is not None else "-"
        mod_s = f"{r.modified_duration:.4f}" if r.modified_duration is not None else "-"
        conv_s = f"{r.convexity:.3f}" if r.convexity is not None else "-"
        dv_s = f"{r.dv01:.5f}" if r.dv01 is not None else "-"
        z_s = f"{r.z_spread * 1e4:.2f}" if r.z_spread is not None else "-"
        print(
            f"{r.bond_id:<16} {r.settlement_date.isoformat():<10} {r.clean_price:10.4f} "
            f"{r.dirty_price:10.4f} {r.accrued_interest:8.4f} {ytm_s:>8} {ytw_s:>8} "
            f"{mac_s:>7} {mod_s:>7} {conv_s:>8} {dv_s:>8} {z_s:>8}"
        )

    if errors:
        print(f"\nIsolated {len(errors)} invalid record(s):")
        for err in errors:
            print(f"  - [{err.index}] {err.bond_id}: {err.reason}")


def run_pricing_pipeline(
    input_path: Path,
    curve_path: Path | None = None,
    demand_path: Path | None = None,
    output_path: Path | None = None,
    precision: int = 8,
    quiet: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end deterministic batch pricing and optional elasticity pipeline."""
    raw_records, default_settle, synth_input = _load_records(input_path)
    curve = _load_curve(curve_path) if curve_path is not None else None

    errors: list[BatchError] = []
    yield_items: list[tuple[int, BondSpec, date, float]] = []
    clean_items: list[tuple[int, BondSpec, date, float]] = []
    dirty_items: list[tuple[int, BondSpec, date, float]] = []
    curve_items: list[tuple[int, BondSpec, date, float]] = []

    for idx, raw in enumerate(raw_records):
        bid = str(raw.get("bond_id", f"ROW-{idx}")).strip() or f"ROW-{idx}"
        try:
            spec, settle, quote = _parse_bond_record(raw, default_settle=default_settle)
            if "yield" in quote:
                yield_items.append((idx, spec, settle, quote["yield"]))
            elif "clean_price" in quote:
                clean_items.append((idx, spec, settle, quote["clean_price"]))
            elif "dirty_price" in quote:
                dirty_items.append((idx, spec, settle, quote["dirty_price"]))
            elif curve is not None:
                curve_items.append((idx, spec, settle, quote.get("z_spread", 0.0)))
            else:
                raise ValidationError("Record must specify 'yield', 'clean_price', 'dirty_price', or a curve.")
        except (BondEngineError, ValueError, KeyError, TypeError) as exc:
            errors.append(BatchError(index=idx, bond_id=bid, reason=str(exc)))

    results: list[PricingResult] = []

    def _collect(sub_items: list[tuple[int, BondSpec, date, float]], out: Any) -> None:
        id_to_orig = {item[1].bond_id: item[0] for item in sub_items}
        for res in out.results:
            if curve is not None and res.z_spread is None and res.settlement_date == curve.reference_date:
                # Attach Z-spread relative to provided zero curve
                matching_spec = next(it[1] for it in sub_items if it[1].bond_id == res.bond_id)
                try:
                    z = solve_z_spread(matching_spec, res.settlement_date, curve, res.dirty_price, price_type="dirty")
                    res = PricingResult(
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
                        z_spread=z,
                    )
                except BondEngineError:
                    pass
            results.append(res)
        for err in out.errors:
            orig_idx = sub_items[err.index][0] if err.index < len(sub_items) else id_to_orig.get(err.bond_id, err.index)
            errors.append(BatchError(index=orig_idx, bond_id=err.bond_id, reason=err.reason))

    if yield_items:
        out_y = price_batch_from_yields(
            [it[1] for it in yield_items],
            [it[2] for it in yield_items],
            [it[3] for it in yield_items],
        )
        _collect(yield_items, out_y)

    if clean_items:
        out_c = solve_ytm_batch(
            [it[1] for it in clean_items],
            [it[2] for it in clean_items],
            [it[3] for it in clean_items],
            price_type="clean",
        )
        _collect(clean_items, out_c)

    if dirty_items:
        out_d = solve_ytm_batch(
            [it[1] for it in dirty_items],
            [it[2] for it in dirty_items],
            [it[3] for it in dirty_items],
            price_type="dirty",
        )
        _collect(dirty_items, out_d)

    if curve_items and curve is not None:
        out_z = price_batch_from_curve(
            [it[1] for it in curve_items],
            [it[2] for it in curve_items],
            curve,
            [it[3] for it in curve_items],
        )
        _collect(curve_items, out_z)

    results_sorted = sorted(results, key=lambda r: (r.bond_id, r.settlement_date.isoformat()))
    errors_sorted = sorted(errors, key=lambda e: (e.index, e.bond_id))

    elasticity_res: ElasticityResult | None = None
    synth_demand = False
    if demand_path is not None:
        elasticity_res, synth_demand = _load_and_estimate_elasticity(demand_path)

    is_synthetic = synth_input or synth_demand
    payload: dict[str, Any] = {
        "errors": [
            {"bond_id": e.bond_id, "index": e.index, "reason": e.reason}
            for e in errors_sorted
        ],
        "precision": precision,
        "results": [_serialize_result(r, precision) for r in results_sorted],
        "synthetic": is_synthetic,
    }
    if elasticity_res is not None:
        payload["elasticity"] = _serialize_elasticity(elasticity_res, precision)

    if not quiet:
        _print_table(results_sorted, errors_sorted, is_synthetic)
        if elasticity_res is not None:
            print(
                f"\nPrice Elasticity of Demand (NON-CAUSAL): {elasticity_res.elasticity:.4f} "
                f"[95% CI: {elasticity_res.ci_95_low:.4f}, {elasticity_res.ci_95_high:.4f}] | "
                f"Holdout RMSE(logQ)={elasticity_res.holdout_rmse_log:.4f}, R2={elasticity_res.holdout_r2:.4f}"
            )
            print(f"  Disclaimer: {elasticity_res.disclaimer}")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canonical_json = json.dumps(payload, sort_keys=True, indent=2) + "\n"
        output_path.write_text(canonical_json, encoding="utf-8")

    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bond-engine",
        description="Deterministic, high-throughput bond pricing and elasticity engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price bonds from JSON or CSV and write sorted JSON.")
    p_price.add_argument("--input", required=True, type=Path, help="Input bonds JSON or CSV file.")
    p_price.add_argument("--curve", type=Path, default=None, help="Optional zero curve JSON file.")
    p_price.add_argument("--demand", type=Path, default=None, help="Optional demand CSV/JSON for elasticity.")
    p_price.add_argument("--output", type=Path, default=None, help="Optional sorted fixed-precision JSON output path.")
    p_price.add_argument("--precision", type=int, default=8, help="Decimal precision for JSON floats.")

    p_bench = sub.add_parser("benchmark", help="Run scalar vs vectorised batch throughput benchmark.")
    p_bench.add_argument("--n-bonds", type=int, default=10_000, help="Number of synthetic bonds to benchmark.")
    p_bench.add_argument("--seed", type=int, default=42, help="RNG seed.")
    p_bench.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")

    args = parser.parse_args(argv)
    if args.command == "price":
        run_pricing_pipeline(
            input_path=args.input,
            curve_path=args.curve,
            demand_path=args.demand,
            output_path=args.output,
            precision=args.precision,
        )
        return 0

    if args.command == "benchmark":
        report = run_benchmark(n_bonds=args.n_bonds, seed=args.seed)
        canonical = json.dumps(report, sort_keys=True, indent=2) + "\n"
        print(canonical)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(canonical, encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
