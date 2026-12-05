"""Deterministic generator for clearly labeled synthetic sample datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def generate_all(data_dir: Path, seed: int = 2026) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic zero curve
    curve_payload = {
        "synthetic": True,
        "data_notice": "SYNTHETIC ZERO CURVE FOR TESTING AND BENCHMARKING ONLY",
        "reference_date": "2026-07-01",
        "day_count": "ACT/365F",
        "compounding": "continuous",
        "tenors": [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0],
        "zero_rates": [0.0410, 0.0420, 0.0435, 0.0450, 0.0462, 0.0480, 0.0495, 0.0510, 0.0530, 0.0540],
    }
    (data_dir / "sample_zero_curve.json").write_text(
        json.dumps(curve_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )

    # 2. Synthetic heterogeneous bond portfolio (JSON)
    portfolio_payload = {
        "synthetic": True,
        "data_notice": "SYNTHETIC BOND PORTFOLIO FOR TESTING AND BENCHMARKING ONLY",
        "settlement_date": "2026-07-01",
        "bonds": [
            {
                "bond_id": "SYNTH-FIXED-30360",
                "issue_date": "2024-01-15",
                "maturity_date": "2031-01-15",
                "coupon_rate": 0.0575,
                "frequency": 2,
                "day_count": "30/360",
                "business_day_convention": "UNADJUSTED",
                "bond_type": "FIXED",
                "yield": 0.0615,
            },
            {
                "bond_id": "SYNTH-FIXED-ICMA-STUB",
                "issue_date": "2025-03-10",
                "maturity_date": "2030-06-30",
                "coupon_rate": 0.0625,
                "frequency": 2,
                "day_count": "ACT/ACT ICMA",
                "eom": True,
                "business_day_convention": "UNADJUSTED",
                "bond_type": "FIXED",
                "clean_price": 102.45,
            },
            {
                "bond_id": "SYNTH-EURO-30E360",
                "issue_date": "2024-07-01",
                "maturity_date": "2029-07-01",
                "coupon_rate": 0.048,
                "frequency": 1,
                "day_count": "30E/360",
                "business_day_convention": "MODIFIED_FOLLOWING",
                "holidays": ["2027-07-01", "2028-07-03"],
                "bond_type": "FIXED",
                "yield": 0.051,
            },
            {
                "bond_id": "SYNTH-ZERO-ACT365F",
                "issue_date": "2025-07-01",
                "maturity_date": "2032-07-01",
                "coupon_rate": 0.0,
                "frequency": 2,
                "day_count": "ACT/365F",
                "bond_type": "ZERO_COUPON",
                "yield": 0.054,
            },
            {
                "bond_id": "SYNTH-AMORT-ACT360",
                "issue_date": "2025-01-01",
                "maturity_date": "2029-01-01",
                "coupon_rate": 0.072,
                "frequency": 4,
                "day_count": "ACT/360",
                "bond_type": "AMORTISING",
                "amortization_schedule": [
                    {"payment_date": "2027-01-01", "principal_amount": 25.0},
                    {"payment_date": "2028-01-01", "principal_amount": 25.0},
                ],
                "clean_price": 101.25,
            },
            {
                "bond_id": "SYNTH-CALLABLE-ISDA",
                "issue_date": "2024-07-01",
                "maturity_date": "2034-07-01",
                "coupon_rate": 0.078,
                "frequency": 2,
                "day_count": "ACT/ACT ISDA",
                "bond_type": "CALLABLE",
                "call_schedule": [
                    {"call_date": "2028-07-01", "call_price": 101.5},
                    {"call_date": "2030-07-01", "call_price": 100.5},
                ],
                "clean_price": 105.8,
            },
            {
                "bond_id": "SYNTH-CURVE-PRICED",
                "issue_date": "2025-07-01",
                "maturity_date": "2033-07-01",
                "coupon_rate": 0.055,
                "frequency": 2,
                "day_count": "ACT/365F",
                "bond_type": "FIXED",
                "z_spread": 0.0115,
            },
            {
                "bond_id": "SYNTH-BAD-ZERO-TIME",
                "issue_date": "2025-07-31",
                "maturity_date": "2026-07-31",
                "settlement_date": "2026-07-30",
                "coupon_rate": 0.05,
                "frequency": 1,
                "day_count": "30/360",
                "clean_price": 100.0,
            },
        ],
    }
    (data_dir / "sample_portfolio.json").write_text(
        json.dumps(portfolio_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Synthetic portfolio CSV
    csv_path = data_dir / "sample_portfolio.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("# SYNTHETIC BOND PORTFOLIO CSV - FOR TESTING AND BENCHMARKING ONLY\n")
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "bond_id",
                "issue_date",
                "maturity_date",
                "settlement_date",
                "coupon_rate",
                "frequency",
                "day_count",
                "business_day_convention",
                "eom",
                "bond_type",
                "yield",
                "clean_price",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "bond_id": "SYNTH-CSV-01",
            "issue_date": "2024-05-15",
            "maturity_date": "2030-05-15",
            "settlement_date": "2026-07-01",
            "coupon_rate": "0.0525",
            "frequency": "2",
            "day_count": "30/360",
            "business_day_convention": "UNADJUSTED",
            "eom": "false",
            "bond_type": "FIXED",
            "yield": "0.058",
            "clean_price": "",
        })
        writer.writerow({
            "bond_id": "SYNTH-CSV-02",
            "issue_date": "2025-01-01",
            "maturity_date": "2029-01-01",
            "settlement_date": "2026-07-01",
            "coupon_rate": "0.0",
            "frequency": "2",
            "day_count": "ACT/365F",
            "business_day_convention": "FOLLOWING",
            "eom": "false",
            "bond_type": "ZERO_COUPON",
            "yield": "",
            "clean_price": "87.50",
        })
        writer.writerow({
            "bond_id": "SYNTH-CSV-03",
            "issue_date": "2024-02-29",
            "maturity_date": "2029-02-28",
            "settlement_date": "2026-07-01",
            "coupon_rate": "0.065",
            "frequency": "2",
            "day_count": "ACT/ACT ICMA",
            "business_day_convention": "UNADJUSTED",
            "eom": "true",
            "bond_type": "FIXED",
            "yield": "0.061",
            "clean_price": "",
        })

    # 4. Synthetic price-demand dataset (NON-CAUSAL benchmark panel)
    rng = np.random.default_rng(seed)
    n = 250
    prices = rng.uniform(88.0, 112.0, size=n)
    spread_bps = rng.uniform(40.0, 240.0, size=n)
    tenor_yrs = rng.uniform(1.5, 15.0, size=n)
    noise = rng.normal(0.0, 0.06, size=n)
    log_q = 14.5 - 1.65 * np.log(prices) + 0.0018 * spread_bps - 0.025 * tenor_yrs + noise
    quantities = np.exp(log_q)

    demand_path = data_dir / "sample_demand.csv"
    with demand_path.open("w", encoding="utf-8", newline="") as f:
        f.write("# SYNTHETIC DEMAND DATA (NON-CAUSAL BENCHMARK PANEL) - FOR TESTING ONLY\n")
        writer = csv.writer(f)
        writer.writerow(["price", "quantity", "spread_bps", "tenor_yrs"])
        for p, q, s, t in zip(prices, quantities, spread_bps, tenor_yrs):
            writer.writerow([f"{p:.6f}", f"{q:.4f}", f"{s:.4f}", f"{t:.4f}"])


if __name__ == "__main__":
    generate_all(Path(__file__).resolve().parent)
