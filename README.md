# Regime Aging and Tail Crashes

Dynamic asset allocation in semi-Markov modulated Normal Inverse Gaussian (NIG) markets.

This repository accompanies the paper

> **Regime Aging and Tail Crashes: Dynamic Asset Allocation in Semi-Markov Modulated Normal Inverse Gaussian Markets**

by Xiaoping Hu (School of Economics and Management, Southeast University).

## Overview

The paper studies the optimal dynamic asset allocation of a constant-relative-risk-aversion (CRRA) investor in a market whose risky asset follows a semi-Markov modulated NIG process with synchronous percentage jump shocks at regime transitions. Lifting the state space by the regime age restores the Markov property and yields a coupled system of Hamilton-Jacobi-Bellman partial integro-differential equations (HJB-PIDEs). These are solved with a characteristics-based exponential integrator combined with an Asmussen-Rosinski small-jump approximation and Gauss-Laguerre quadrature.

## Repository structure

```
.
├── data/             # S&P 500 prices and calibrated estimates (CSV)
├── output/           # Solver and backtest results (CSV)
├── figures/          # Figures reported in the paper (PNG)
├── julia/            # Julia implementation: calibration, solver, backtest
├── fetch_sp500.py    # S&P 500 daily closes (Sina Finance / Eastmoney)
├── fetch_data.py     # S&P 500 daily closes (Eastmoney / Stooq)
└── check_data.py     # Data-quality report for the downloaded series
```

## Data

`data/` contains the raw prices and the calibrated estimates:

- `sp500_daily.csv` — S&P 500 daily closing prices, 2004-01-02 to 2026-12-18.
- `regime_state.csv` — Pagan-Sossounov bull/bear classification (state 1 = bull, 2 = bear).
- `calibration_primary.csv` — primary Weibull/NIG calibration for the two regimes.
- `vol_regime_state.csv`, `vol_calibration.csv` — auxiliary volatility-based regime classification.
- `calibration_M2.csv`, `P_trans_M2.csv`, `regime_posterior_M2.csv` — two-regime hidden semi-Markov model (HSMM) estimates.
- `calibration_M3.csv`, `P_trans_M3.csv`, `regime_posterior_M3.csv` — three-regime HSMM estimates.

`output/` contains the solver and backtest results:

- `allocation_base.csv` — optimal weights against regime age (base case).
- `sens_k.csv`, `sens_beta.csv`, `sens_rho.csv`, `sens_gamma.csv` — comparative statics.
- `backtest_*.csv` — out-of-sample strategy returns for the five strategies.
- `backtest_metrics.csv` — Sharpe, Sortino, drawdown and return/volatility statistics.

## Code

The numerical implementation is in Julia (>= 1.11). Install the dependencies with

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
```

Reproduction order:

1. `julia --project=julia julia/run_vol_calibration.jl` — Pagan-Sossounov regime classification and Weibull/NIG calibration (writes `regime_state.csv`, `calibration_primary.csv`).
2. `julia --project=julia julia/run_calibration.jl` — HSMM robustness estimation (writes the `_M2`/`_M3` files).
3. `julia --project=julia julia/run_solver.jl` — solves the HJB-PIDE and runs the comparative statics.
4. `julia --project=julia julia/run_backtest.jl` — out-of-sample backtest of the five strategies.

The data downloaders (`fetch_sp500.py`, `fetch_data.py`) and the data-quality check (`check_data.py`) are standalone Python 3 scripts.

## Citation

Xiaoping Hu (corresponding author), School of Economics and Management, Southeast University, Nanjing, China. E-mail: hxpnj@seu.edu.cn.
