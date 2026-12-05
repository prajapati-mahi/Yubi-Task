**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Mahi Prajapati  
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE10098  
**GitHub Repository Link:** https://github.com/prajapati-mahi/Yubi-Task  
**Target Commit Hash:** `f57c8329e4c57172936745fef74cf7b073ae9a9e`

## 1. Problem Definition
Institutional fixed-income desks require a deterministic, audit-grade engine that converts bond term sheets and market quotes into clean/dirty prices, yields, risk sensitivities, curve spreads, and demand elasticity without silent numeric drift or batch-halting failures.

## 2. Solution Approach with Use Case
**Use Case:** An analyst ingests a heterogeneous portfolio JSON/CSV (fixed, zero-coupon, amortising, callable bonds across six day-count conventions), a zero curve, and an issuance price-demand panel.
1. CLI parses records independently, isolating invalid bonds into structured errors without halting valid rows.
2. Backward schedule generator constructs cash flows from maturity with EOM rules, short front stubs, and holiday rolls.
3. Scalar and vectorised NumPy engines compute prices, accrued interest, YTM/YTW, risk metrics, and Z-spreads.
4. Elasticity estimator fits log-log OLS with controls, seeded bootstrap 95% CIs, and holdout error metrics.
5. Engine prints an aligned table and writes byte-identical sorted fixed-precision JSON.

**Decision Trade-Off:** Chose pure Python 3.13 + NumPy over C++/Cython extensions to guarantee zero-compiler container reproducibility (`python:3.13-slim`, hash-locked) while achieving >345k bonds/sec in the vectorised kernel.

## 3. User Interface
The CLI (`python -m bond_engine`) offers `price` and `benchmark` subcommands (`--input`, `--curve`, `--demand`, `--output`, `--precision`). It prints a tabular portfolio summary (clean/dirty, accrued, YTM, YTW, durations, convexity, DV01, Z-spread), isolated errors, a non-causal elasticity line, and sorted JSON.

## 4. System Architecture & Technical Approach
- **Day Counts & Schedules:** Implements `30/360` (US NASD), `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, and `ACT/ACT ICMA`. Schedules step backward from maturity using integer month offsets from the maturity anchor to eliminate month-end drift, adjusting payment dates via `Following`, `Modified Following`, or `Preceding`.
- **Pricing, Risk & Curves:** Periodic dirty price $P(y) = \sum_i CF_i (1 + y/f)^{-f t_i}$, analytic modified duration $-\frac{1}{P}\frac{dP}{dy}$, convexity $\frac{1}{P}\frac{d^2P}{dy^2}$, and DV01. `ZeroCurve` interpolates $\ln DF(t)$ linearly with flat zero-rate extrapolation; Z-spread solves $\sum_i CF_i DF(t_i) e^{-z t_i} = P_{\text{dirty}}$. Bracketed Newton-Raphson combines analytic derivatives with bisection safeguards (`tol=1e-12`).
- **Batch Engine:** `PreparedBatch` packs schedules into contiguous `(N, M)` `float64` zero-padded tensors, replacing `pow()` with SIMD `exp((-f * ln(1 + y/f)) * t)`.
- **Elasticity:** Estimates $\ln Q_i = \beta_0 + \varepsilon_P \ln P_i + \gamma^\top X_i + u_i$ via SVD (`np.linalg.lstsq`), 1,000 seeded bootstrap resamples (`default_rng`), and 80/20 holdout evaluation. Explicitly flags `is_causal = false` because observational price-quantity data reflects simultaneity and confounders.

## 5. Invariants, Concurrency & Edge Conditions
Verified across 33 automated tests (including Excel `PRICE`/`YIELD`/`DURATION`/`MDURATION` and ISDA `ACT/ACT` parity):
- **Invariants:** Strict monotonicity and convexity of $P(y)$; price$\leftrightarrow$YTM and curve$\leftrightarrow$Z-spread round-trips (`<1e-10`); analytic vs finite-difference risk (`<1e-6` rel); amortising principal conservation; scalar-batch parity (`<1e-11`); deterministic output.
- **Edge Cases & Concurrency:** Frozen dataclasses allow lock-free horizontal sharding. Rejects `NaN`/`Inf`, impossible prices, malformed term sheets, leap-year/EOM traps, and zero time to maturity (`30/360` Jul 30→31 raises `UndefinedYieldError`).

## 6. Empirical Benchmarks & Performance Metrics
Measured inside the pinned **Docker container (`python:3.13-slim`, Python 3.13.18, NumPy 2.2.3, Linux x86_64, 12 CPUs)** over **10,000 synthetic bonds** (`seed=42`, 2–20y tenors, mixed conventions; scalar sampled on 2,000 bonds, median of 5 kernel runs):
- **Pricing (10k):** Scalar est. `1.9404 s` (`143.50 µs` p50, `494.13 µs` p95, `797.19 µs` p99); pre-compiled batch kernel `0.0289 s` (**345,952 bonds/sec**, `2.89 µs/bond`, **67.13× speedup**); cold E2E `2.2963 s`.
- **YTM Solving (10k):** Scalar est. `3.9347 s` (`287.86 µs` p50, `1,004.08 µs` p95, `1,780.08 µs` p99); pre-compiled batch kernel `0.1142 s` (**87,585 bonds/sec**, `11.42 µs/bond`, **34.46× speedup**); cold E2E `3.2078 s` (`1.23×`); 250-bond micro-batch kernel `3.96 ms` p50 / `7.37 ms` p95.

## 7. Trade-Off Analysis & Scalability Limits
Dense `(N, M)` zero-padded matrices waste FLOPs when long monthly bonds (`M=360`) mix with short zeros (`M=1`), and cold schedule generation (`2.72 s` for 10k) is Python `datetime.date` / dataclass object-bound. At **10× scale (100k+ bonds)**, remediation requires: (1) tenor-bucketed or CSR sparse-ragged cash-flow arrays, (2) NumPy `datetime64[D]` vectorised schedule generation, and (3) `ProcessPoolExecutor` or Cython workers across cores.

## 8. AI Assistance Audit Log
**Tools Used:** Antigravity IDE assistant powered by Gemini 4 Hydrogen (High).
- **Flaw 1 (Batch Slowdown):** Initial `batch.py` used `np.power(base, -f * t)` over padded `(10000, 80)` arrays with eager boolean slicing, taking `4.94 s` (`0.36×` vs scalar). **Diagnosis & Fix:** `pow()` ran per padded zero and boolean indexing copied arrays; switched to `np.exp((-f * np.log(base))[:, None] * times)` and `PreparedBatch` separation (`26.47×` kernel speedup).
- **Flaw 2 (FD Cancellation):** Initial finite-difference test used `eps=1e-6` for second-order convexity, failing (`0.40616` vs `0.40621`) from float64 cancellation over $10^{-12}$. **Diagnosis & Fix:** Changed convexity step to $h = 10^{-4} \approx \epsilon_{\text{mach}}^{1/4}$, achieving `<1e-6` relative accuracy.
