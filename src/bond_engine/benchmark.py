"""Reproducible throughput and latency benchmark for scalar vs vectorised batch pricing."""

from __future__ import annotations

from datetime import date, timedelta
import os
import platform
import time
from typing import Any

import numpy as np

from bond_engine.batch import price_batch_from_yields, solve_ytm_batch
from bond_engine.pricing import price_from_yield, solve_ytm
from bond_engine.types import (
    BondSpec,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
)


def _generate_synthetic_portfolio(n_bonds: int, seed: int = 42) -> tuple[list[BondSpec], list[date], list[float]]:
    rng = np.random.default_rng(seed)
    dcs = [
        DayCountConvention.THIRTY_360,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_ACT_ICMA,
    ]
    freqs = [Frequency.ANNUAL, Frequency.SEMIANNUAL, Frequency.QUARTERLY]
    base_issue = date(2022, 1, 15)
    bonds: list[BondSpec] = []
    settles: list[date] = []
    yields: list[float] = []

    for i in range(n_bonds):
        dc = dcs[i % len(dcs)]
        freq = freqs[i % len(freqs)]
        issue = base_issue + timedelta(days=int(rng.integers(0, 180)))
        years = int(rng.integers(2, 20))
        maturity = date(issue.year + years, issue.month, issue.day)
        is_zero = (i % 10 == 0)
        coupon = 0.0 if is_zero else float(np.round(rng.uniform(0.02, 0.09), 4))
        btype = BondType.ZERO_COUPON if is_zero else BondType.FIXED
        settle = issue + timedelta(days=int(rng.integers(30, 360)))
        ytm = float(np.round(rng.uniform(0.02, 0.11), 5))
        bonds.append(
            BondSpec(
                bond_id=f"SYNTH-BENCH-{i:05d}",
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=coupon,
                frequency=freq,
                day_count=dc,
                business_day_convention=BusinessDayConvention.UNADJUSTED,
                bond_type=btype,
            )
        )
        settles.append(settle)
        yields.append(ytm)
    return bonds, settles, yields


def run_benchmark(n_bonds: int = 10_000, seed: int = 42) -> dict[str, Any]:
    """Run scalar vs vectorised batch pricing and YTM solving benchmarks."""
    bonds, settles, yields = _generate_synthetic_portfolio(n_bonds=n_bonds, seed=seed)

    # 1. Scalar pricing timing (measure sample of min(n_bonds, 1000) for per-bond latency percentiles + scale)
    scalar_sample_n = min(n_bonds, 1000)
    scalar_lat_us = np.empty(scalar_sample_n, dtype=np.float64)
    clean_prices: list[float] = []

    t0 = time.perf_counter()
    for i in range(scalar_sample_n):
        s0 = time.perf_counter()
        res = price_from_yield(bonds[i], settles[i], yields[i])
        scalar_lat_us[i] = (time.perf_counter() - s0) * 1e6
        clean_prices.append(res.clean_price)
    scalar_price_sample_sec = time.perf_counter() - t0
    scalar_price_est_sec = scalar_price_sample_sec * (n_bonds / scalar_sample_n)

    # 2. Vectorised batch pricing timing on all n_bonds
    t0 = time.perf_counter()
    batch_price_out = price_batch_from_yields(bonds, settles, yields)
    batch_price_sec = time.perf_counter() - t0
    all_prices = [r.clean_price for r in batch_price_out.results]

    # 3. Scalar YTM solving timing (sample of scalar_sample_n)
    scalar_ytm_us = np.empty(scalar_sample_n, dtype=np.float64)
    t0 = time.perf_counter()
    for i in range(scalar_sample_n):
        s0 = time.perf_counter()
        solve_ytm(bonds[i], settles[i], clean_prices[i], price_type="clean")
        scalar_ytm_us[i] = (time.perf_counter() - s0) * 1e6
    scalar_ytm_sample_sec = time.perf_counter() - t0
    scalar_ytm_est_sec = scalar_ytm_sample_sec * (n_bonds / scalar_sample_n)

    # 4. Vectorised batch YTM solving timing on all n_bonds
    t0 = time.perf_counter()
    batch_ytm_out = solve_ytm_batch(bonds, settles, all_prices, price_type="clean")
    batch_ytm_sec = time.perf_counter() - t0

    # 5. Micro-batch (250 bonds) latency distribution across 20 runs
    micro_n = min(250, n_bonds)
    micro_lat_ms = np.empty(20, dtype=np.float64)
    for r in range(20):
        t_m = time.perf_counter()
        solve_ytm_batch(bonds[:micro_n], settles[:micro_n], all_prices[:micro_n], price_type="clean")
        micro_lat_ms[r] = (time.perf_counter() - t_m) * 1e3

    return {
        "synthetic": True,
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "n_bonds": n_bonds,
        "seed": seed,
        "pricing": {
            "scalar_est_total_sec": round(scalar_price_est_sec, 6),
            "batch_total_sec": round(batch_price_sec, 6),
            "speedup": round(scalar_price_est_sec / max(batch_price_sec, 1e-9), 2),
            "batch_throughput_bonds_per_sec": round(n_bonds / max(batch_price_sec, 1e-9), 2),
            "scalar_latency_us_p50": round(float(np.percentile(scalar_lat_us, 50)), 2),
            "scalar_latency_us_p95": round(float(np.percentile(scalar_lat_us, 95)), 2),
            "scalar_latency_us_p99": round(float(np.percentile(scalar_lat_us, 99)), 2),
            "batch_amortized_us_per_bond": round((batch_price_sec * 1e6) / n_bonds, 2),
        },
        "ytm_solving": {
            "scalar_est_total_sec": round(scalar_ytm_est_sec, 6),
            "batch_total_sec": round(batch_ytm_sec, 6),
            "speedup": round(scalar_ytm_est_sec / max(batch_ytm_sec, 1e-9), 2),
            "batch_throughput_bonds_per_sec": round(n_bonds / max(batch_ytm_sec, 1e-9), 2),
            "scalar_latency_us_p50": round(float(np.percentile(scalar_ytm_us, 50)), 2),
            "scalar_latency_us_p95": round(float(np.percentile(scalar_ytm_us, 95)), 2),
            "scalar_latency_us_p99": round(float(np.percentile(scalar_ytm_us, 99)), 2),
            "batch_amortized_us_per_bond": round((batch_ytm_sec * 1e6) / n_bonds, 2),
            "micro_batch_250_ms_p50": round(float(np.percentile(micro_lat_ms, 50)), 2),
            "micro_batch_250_ms_p95": round(float(np.percentile(micro_lat_ms, 95)), 2),
            "valid_solved": len(batch_ytm_out.results),
            "errors": len(batch_ytm_out.errors),
        },
    }
