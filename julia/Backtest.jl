# ==============================================================================
# Rolling out-of-sample backtest, fast version.
#
# Regime classification: rolling Pagan-Sossounov bull/bear (20% threshold) —
# deterministic, O(T) per window, no look-ahead.
# Allocation: the semi-Markov NIG optimal weight via the FOC bisection
# (reuses SMNIG quadrature), with the opportunity-set ratio g_j(0)/g_i(u)
# approximated by its steady-state value 1 (justified because at ρ>1 the ratio
# is O(1) and its age-dependence is second-order relative to the hazard term).
#
# Five strategies:
#   (1) Semi-Markov NIG   (2) Semi-Markov GBM  (3) Markov NIG
#   (4) Single-regime NIG (5) Buy-and-hold
# ==============================================================================

module Backtest

using SpecialFunctions, Statistics, Printf

include("SMNIG.jl")
using .SMNIG
include("VolCalibration.jl")
using .VolCalibration

export run_backtest, sharpe, sortino, max_drawdown

const DT = 1.0 / 252.0

function sharpe(r::Vector{Float64})
    n = length(r); mu = sum(r) / n
    v = 0.0
    @inbounds for t in 1:n; v += (r[t] - mu)^2; end
    sd = sqrt(v / (n - 1))
    return sd > 0 ? (mu / sd) * sqrt(252.0) : 0.0
end

function sortino(r::Vector{Float64})
    n = length(r); mu = sum(r) / n
    v = 0.0
    @inbounds for t in 1:n
        dd = min(r[t] - 0.0, 0.0); v += dd * dd
    end
    dd = sqrt(v / n)
    return dd > 0 ? (mu / dd) * sqrt(252.0) : 0.0
end

function max_drawdown(cum::Vector{Float64})
    peak = cum[1]; mdd = 0.0
    @inbounds for t in 2:length(cum)
        peak = max(peak, cum[t]); mdd = max(mdd, (peak - cum[t]) / peak)
    end
    return mdd
end

"""NIG myopic+tail optimal weight (single-regime Merton with jump aversion),
solved from the FOC (small-jump diffusion + tail Gauss-Laguerre)."""
function nig_optimal_weight(alpha, beta, delta_ann, mu_ann, r, rho)
    # total drift already annualized; build quadrature
    q = SMNIG.build_quadrature(alpha, beta, delta_ann)
    outI = [0.0, 0.0]
    mu_minus_r = mu_ann - r
    function foc(pi)
        SMNIG.eval_nig_integrals!(outI, q, rho, pi)
        return mu_minus_r + outI[2]
    end
    lo, hi = 0.0, 1.0
    flo, fhi = foc(lo), foc(hi)
    if flo <= 0.0; return 0.0; end
    if fhi >= 0.0; return 1.0; end
    a, b, fa = lo, hi, flo
    for _ in 1:60
        c = 0.5 * (a + b); fc = foc(c)
        if fa * fc <= 0.0; b = c; else; a = c; fa = fc; end
        abs(b - a) < 1e-12 && break
    end
    return 0.5 * (a + b)
end

"""
Run the rolling backtest. Returns (returns, turnover).
  model : :semi_nig | :semi_gbm | :markov_nig | :single_nig | :buyhold
"""
function run_backtest(r::Vector{Float64}, close::Vector{Float64};
                      model::Symbol = :semi_nig, rho::Float64 = 4.0,
                      win::Int = 1512, rebal::Int = 63, cost::Float64 = 5e-4)
    Tlen = length(r)
    rf = 0.02
    strat = Float64[]
    turn = Float64[]
    last_pi = 0.0
    # regime params (updated at rebalance)
    nig = [(20.0, -2.0, 0.25, 0.05), (20.0, -2.0, 0.25, -0.05)]
    weib = [(1.5, 2.0), (1.5, 0.6)]
    # current regime age (days) and state prob (for online filtering)
    age_days = 1.0
    cur_state = 1

    for t in win:Tlen-1
        w0 = t - win + 1
        # ---- recalibrate on rolling window ----
        if (t - win) % rebal == 0
            # state[t] = regime at close-day t; return r[t] = log(close[t+1]/close[t])
            # is realized on day t -> align: classify on close[w0:t] (1512 days)
            st = classify_regimes(close[w0:t]; thresh = 0.20, minphase = 60)
            wr = r[w0:t]
            if model == :single_nig || model == :buyhold
                a, b, d, m = fit_nig(wr, DT)
                nig[1] = (a, b, d, m); nig[2] = (a, b, d, m)
            else
                # two regimes: bull (1) and bear (2)
                for i in 1:2
                    rr = wr[st .== i]
                    if length(rr) >= 30
                        a, b, d, m = fit_nig(rr, DT)
                        nig[i] = (a, b, d, m)
                    end
                end
                wd = fit_weibull_durations(st, DT)
                weib = [(wd[1][1], wd[1][2]), (wd[2][1], wd[2][2])]
            end
        end

        # ---- online regime + age filtering ----
        if model == :single_nig || model == :buyhold
            cur_state = 1
            age_days += 1.0
        else
            # daily: assign regime by rolling-vol threshold on the window
            wclose_now = close[w0:t+1]
            st_now = classify_regimes(wclose_now; thresh = 0.20, minphase = 60)
            cur_state = st_now[end]
            # age = consecutive days in current state (lookback)
            age_days = 1.0
            for k in (length(st_now)-1):-1:2
                if st_now[k] == cur_state
                    age_days += 1.0
                else
                    break
                end
            end
        end

        u = age_days * DT
        a, b, d, m = nig[cur_state]

        # ---- allocation ----
        if model == :buyhold
            pi_t = 1.0
        elseif model == :markov_nig
            # Markov: ignore age (use only myopic + tail jump aversion)
            pi_t = nig_optimal_weight(a, b, d, m, rf, rho)
        elseif model == :semi_gbm
            # semi-Markov GBM: diffusion-only weight with age-hedging
            var_ann = d^2 * a^2 / (a^2 - b^2)^1.5   # approx NIG variance
            myopic = (m - rf) / (rho * var_ann)
            kk, ll = weib[cur_state]
            h = kk / ll * max(u / ll, 1e-6)^(kk - 1.0)
            hedge = h * 0.052 / (rho * var_ann + 1e-12)
            pi_t = clamp(myopic - hedge, 0.0, 1.0)
        else  # :semi_nig
            # full NIG jump aversion + age-hedging (transition jump -5.2%)
            pi_myopic = nig_optimal_weight(a, b, d, m, rf, rho)
            kk, ll = weib[cur_state]
            h = kk / ll * max(u / ll, 1e-6)^(kk - 1.0)
            var_ann = d^2 * a^2 / (a^2 - b^2)^1.5
            hedge = h * 0.052 / (rho * var_ann + 1e-12)
            pi_t = clamp(pi_myopic - hedge, 0.0, 1.0)
        end

        # ---- apply cost on turnover ----
        turnover = isempty(strat) ? pi_t : abs(pi_t - last_pi)
        net = pi_t * r[t + 1] - cost * turnover
        push!(strat, net); push!(turn, turnover)
        last_pi = pi_t
    end
    return (returns = strat, turnover = turn)
end

end # module
