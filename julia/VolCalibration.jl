# ==============================================================================
# Primary calibration: Pagan-Sossounov (2003) bull/bear classification,
# followed by (a) Weibull sojourn-duration MLE and (b) NIG return MLE.
#
# Bull/bear phases are identified by 20% cumulative price thresholds relative
# to the running peak/trough, with a minimum-phase-length filter to avoid
# whipsaws.  This is the standard, citable method in the bull/bear literature
# (Pagan & Sossounov 2003, J. Applied Econometrics; Maheu & McCurdy 2000) and
# yields clean multi-year regimes suitable for duration-dependence analysis.
# ==============================================================================

module VolCalibration

using SpecialFunctions, Optim, Statistics, Printf

export classify_regimes, fit_weibull_durations, fit_nig, transition_jumps

const PI = π

"""
Pagan-Sossounov bull/bear classification.
  price : daily closing prices (ascending)
  thresh: cumulative move threshold (0.20 = 20%)
  minphase: minimum phase length in days (to filter whipsaws)
Returns (state, idx) where state[t] = 1 (bull) / 2 (bear).
"""
function classify_regimes(price::Vector{Float64}; thresh::Float64 = 0.20,
                          minphase::Int = 90)
    Tlen = length(price)
    state = ones(Int, Tlen)
    peak = price[1]; trough = price[1]
    cur = 1   # 1 = bull, 2 = bear
    phase_start = 1
    for t in 2:Tlen
        p = price[t]
        if cur == 1
            peak = max(peak, p)
            if p <= peak * (1.0 - thresh)
                # candidate bear; enforce minimum phase length
                if t - phase_start >= minphase
                    cur = 2; trough = p; phase_start = t
                end
            end
        else
            trough = min(trough, p)
            if p >= trough * (1.0 + thresh)
                if t - phase_start >= minphase
                    cur = 1; peak = p; phase_start = t
                end
            end
        end
        state[t] = cur
    end
    return state
end

"""Weibull MLE on observed sojourn durations (in days -> years)."""
function fit_weibull_durations(state::Vector{Int}, dt::Float64)
    M = 2
    res = Vector{Tuple{Float64,Float64,Float64,Float64}}(undef, M)
    for i in 1:M
        durs = Float64[]
        cur = 0
        for t in 1:length(state)
            if state[t] == i
                cur += 1
            elseif cur > 0
                push!(durs, cur * dt); cur = 0
            end
        end
        cur > 0 && push!(durs, cur * dt)
        if length(durs) < 3
            res[i] = (1.0, 1.0, mean(durs), std(durs))
            continue
        end
        n = length(durs)
        mean_d = sum(durs) / n
        function nll(th::Vector{Float64})
            k = exp(th[1]); lam = exp(th[2])
            s = 0.0
            @inbounds for d in durs
                s -= log(k / lam) + (k - 1) * log(d / lam) - (d / lam)^k
            end
            return s
        end
        th0 = [log(1.5), log(max(mean_d, 0.05))]
        res_opt = optimize(nll, th0, NelderMead(), Optim.Options(iterations = 1000))
        th = Optim.minimizer(res_opt)
        res[i] = (exp(th[1]), exp(th[2]), mean_d, std(durs))
    end
    return res
end

"""Unweighted NIG MLE (annualized output)."""
function fit_nig(r::Vector{Float64}, dt::Float64)
    n = length(r)
    n < 3 && return (20.0, -2.0, 0.25, 0.0)
    m1 = mean(r); m2 = mean((r .- m1).^2); m3 = mean((r .- m1).^3); m4 = mean((r .- m1).^4)
    m2 = max(m2, 1e-20)
    skew = m3 / (m2^1.5 + 1e-20)
    kurt = max(m4 / (m2^2 + 1e-20) - 3.0, 0.5)
    if 3 * kurt <= 5 * skew^2 + 0.2; kurt = (5 * skew^2 + 0.5) / 3; end
    xi = 3.0 / max(kurt - (5.0 / 3.0) * skew^2, 1e-6)
    chi = clamp(skew * sqrt(xi / 3.0), -0.99 * sqrt(xi), 0.99 * sqrt(xi))
    a0 = sqrt(xi / (m2 * max(1 - chi^2 / xi, 1e-6)))
    b0 = a0 * chi / sqrt(xi)
    d0 = sqrt(m2 * xi * max(1 - chi^2 / xi, 1e-6))
    m0 = m1 - d0 * b0 / sqrt(a0^2 - b0^2)
    if any(!isfinite, (a0, b0, d0, m0))
        a0, b0, d0, m0 = 20.0, -2.0, 0.25, 0.0
    end
    function nll(th::Vector{Float64})
        alpha = exp(th[1]); beta = alpha * tanh(th[2]); delta = exp(th[3]); mu = th[4]
        s = 0.0
        @inbounds for x in r
            dx = x - mu; arg = sqrt(delta^2 + dx^2); g = sqrt(alpha^2 - beta^2)
            lk = log(besselkx(1, alpha * arg)) - alpha * arg
            s -= (log(alpha * delta / PI) + delta * g + beta * dx + lk - log(arg))
        end
        return s
    end
    th0 = [log(max(a0, 1.0)), atanh(clamp(b0 / a0, -0.95, 0.95)), log(max(d0, 1e-5)), m0]
    res = optimize(nll, th0, NelderMead(), Optim.Options(iterations = 3000, x_abstol = 1e-8))
    th = Optim.minimizer(res)
    alpha = exp(th[1]); beta = alpha * tanh(th[2]); delta_d = exp(th[3]); mu_d = th[4]
    return alpha, beta, delta_d / dt, mu_d / dt
end

"""Transition-jump (gamma_ij) and exit-age statistics from a hard state path."""
function transition_jumps(r::Vector{Float64}, state::Vector{Int}, dt::Float64)
    Tlen = length(r)
    age = zeros(Int, Tlen); age[1] = 1
    for t in 2:Tlen
        age[t] = state[t] == state[t-1] ? age[t-1] + 1 : 1
    end
    out = Dict{Tuple{Int,Int},Tuple{Float64,Int,Float64}}()
    for t in 2:Tlen
        i, j = state[t-1], state[t]
        i == j && continue
        key = (i, j)
        gam = exp(r[t]) - 1.0
        if haskey(out, key)
            g0, n0, a0 = out[key]
            out[key] = (g0 + gam, n0 + 1, a0 + age[t-1] * dt)
        else
            out[key] = (gam, 1, age[t-1] * dt)
        end
    end
    for key in keys(out)
        g, n, a = out[key]
        out[key] = (g / n, n, a / n)
    end
    return out
end

end # module
