# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income valuation, curve analytics, and demand elasticity engine built in Python 3.13 and NumPy.

---

## Architecture & Execution Flow

```text
JSON / CSV Input (Term Sheets, Curves, Demand Panel)
   │
   ▼
[cli.py] ──► Row-level validation & bad-bond isolation (BatchError)
   │
   ├──► [daycount.py]   30/360, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA
   ├──► [calendars.py]  Weekend + holiday adjustment (Following, Modified Following, Preceding)
   ├──► [schedule.py]   Backward from maturity, EOM rule, short front stub, Fixed/Zero/Amort/Callable
   ├──► [curves.py]     ZeroCurve with log-linear discount factor interpolation
   ├──► [pricing.py]    Clean/dirty, accrued, bracketed Newton YTM, YTW, Dur/ModDur/Conv/DV01, Z-spread
   ├──► [batch.py]      Contiguous (N, M) tensors + SIMD exp(log) vectorised kernel & batched Newton
   └──► [elasticity.py] Log-log OLS with controls, seeded bootstrap 95% CI, holdout error (NON-CAUSAL)
   │
   ▼
Formatted Stdout Table + Byte-Identical Sorted Fixed-Precision JSON
```

---

## Quick Start (One-Command Reproducible Run)

```bash
make run
```

`make run` builds the pinned `python:3.13-slim@sha256:...` container using hash-verified `requirements.lock` (`--require-hashes --no-deps`), then executes end-to-end inside Docker:
1. Full test suite (`python -m pytest tests -v`) — 33 unit, Excel/ISDA parity, invariant, and edge-case tests
2. Sample portfolio valuation on explicitly labeled **synthetic** data (`data/sample_portfolio.json`, `data/sample_zero_curve.json`, `data/sample_demand.csv`)
3. 10,000-bond scalar vs vectorised batch throughput benchmark

### Direct Docker / Local CLI Commands

```bash
# Build and run default end-to-end pipeline in Docker
docker build -t yubi-bond-engine:latest .
docker run --rm yubi-bond-engine:latest

# Run CLI locally (Python 3.12+/3.13, NumPy, pytest)
PYTHONPATH=src python -m bond_engine price \
  --input data/sample_portfolio.json \
  --curve data/sample_zero_curve.json \
  --demand data/sample_demand.csv \
  --output output/sample_results.json

# Run 10,000-bond benchmark
PYTHONPATH=src python -m bond_engine benchmark --n-bonds 10000 --seed 42
```

---

## Key Design Guarantees

- **Strict Financial Conventions**: Matches Microsoft Excel's documented `PRICE`, `YIELD`, `DURATION`, `MDURATION` examples and ISDA 2006 Actual/Actual leap-year splitting.
- **Zero-Time Guard**: Rejects zero day-count time to maturity (e.g., `30/360` from `2026-07-30` to `2026-07-31`) with `UndefinedYieldError`.
- **Bad-Record Isolation**: Malformed term sheets, `NaN`/infinite numbers, or impossible prices are isolated per record into `"errors"` without halting valid bonds in the batch.
- **Determinism**: Fixed seeds (`np.random.default_rng`), sorted output records, sorted JSON keys, and fixed-precision rounding yield byte-for-byte identical outputs across runs.
- **Synthetic Data Notice**: All files under `data/` are **synthetic** (generated deterministically by `data/generate_synthetic_data.py`), and elasticity estimates are explicitly flagged `is_causal: false` (reduced-form observational association, not causal).
