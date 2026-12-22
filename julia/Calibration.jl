# ==============================================================================
# Two-stage empirical calibration:  HSMM (discrete-Weibull sojourn) EM  +
# weighted NIG maximum likelihood.
#
# The HSMM forward-backward follows the standard explicit-duration formulation
# (Rabiner 1989; Bulla & Bulla 2006; Yu 2010) with per-step scaling to avoid
# underflow.  Expected duration counts are RESET every EM iteration (a common
# bug is to accumulate them across iterations).
# ==============================================================================

module Calibration

using SpecialFunctions
using Optim
using Statistics
using LinearAlgebra
using Printf

export fit_hsmm_em!, fit_weighted_nig, nig_mom_init

const PI = π

# ------------------------------------------------------------------------------
# NIG log-likelihood with scaled Bessel K (no underflow on crash days)
# ------------------------------------------------------------------------------

@inline function nig_logpdf(x::Float64, alpha::Float64, beta::Float64,
                            delta::Float64, mu_loc::Float64)
    dx = x - mu_loc
    arg = sqrt(delta * delta + dx * dx)
    gamma = sqrt(alpha * alpha - beta * beta)
    log_k1 = log(besselkx(1, alpha * arg)) - alpha * arg
    return log(alpha * delta / PI) + delta * gamma + beta * dx + log_k1 - log(arg)
end

# ------------------------------------------------------------------------------
# Method-of-moments initializer (guarded against degenerate weights -> NaN)
# ------------------------------------------------------------------------------

function nig_mom_init(r::Vector{Float64}, w::Vector{Float64})
    n = length(r)
    wsum = 0.0
    @inbounds for t in 1:n; wsum += w[t]; end
    if wsum < 1e-12
        # degenerate regime: fall back to the whole-sample moments
        wsum = 0.0
        @inbounds for t in 1:n; w[t] = 1.0; wsum += 1.0; end
    end
    m1 = 0.0
    @inbounds for t in 1:n; m1 += w[t] * r[t]; end
    m1 /= wsum
    m2 = 0.0; m3 = 0.0; m4 = 0.0
    @inbounds for t in 1:n
        d = r[t] - m1
        m2 += w[t] * d * d
        m3 += w[t] * d * d * d
        m4 += w[t] * d * d * d * d
    end
    m2 /= wsum; m3 /= wsum; m4 /= wsum
    if m2 < 1e-20
        m2 = 1e-8
    end
    skew = m3 / (m2^1.5 + 1e-20)
    kurt = m4 / (m2 * m2 + 1e-20) - 3.0
    kurt = max(kurt, 0.5)
    if 3.0 * kurt <= 5.0 * skew * skew + 0.2
        kurt = (5.0 * skew * skew + 0.5) / 3.0
    end
    xi = 3.0 / max(kurt - (5.0 / 3.0) * skew * skew, 1e-6)
    chi = skew * sqrt(xi / 3.0)
    chi = clamp(chi, -0.99 * sqrt(xi), 0.99 * sqrt(xi))
    alpha = sqrt(xi / (m2 * max(1.0 - chi * chi / xi, 1e-6)))
    beta = alpha * chi / sqrt(xi)
    delta = sqrt(m2 * xi * max(1.0 - chi * chi / xi, 1e-6))
    mu_loc = m1 - delta * beta / sqrt(alpha * alpha - beta * beta)
    return alpha, beta, delta, mu_loc
end

# ------------------------------------------------------------------------------
# Weighted NIG MLE (Nelder-Mead on transformed unconstrained params)
# ------------------------------------------------------------------------------

function fit_weighted_nig(r::Vector{Float64}, weights::Vector{Float64})
    a0, b0, d0, m0 = nig_mom_init(r, weights)
    theta0 = [log(max(a0, 1.0)),
              atanh(clamp(b0 / a0, -0.95, 0.95)),
              log(max(d0, 1e-5)),
              m0]
    n = length(r)

    function negll(th::Vector{Float64})
        alpha = exp(th[1]); beta = alpha * tanh(th[2])
        delta = exp(th[3]); mu_loc = th[4]
        s = 0.0
        @inbounds for t in 1:n
            wt = weights[t]
            wt > 1e-8 || continue
            s -= wt * nig_logpdf(r[t], alpha, beta, delta, mu_loc)
        end
        return s
    end

    res = optimize(negll, theta0, NelderMead(),
                   Optim.Options(iterations = 3000, x_abstol = 1e-8,
                                 f_tol = 1e-9, g_tol = 1e-7))
    th = Optim.minimizer(res)
    alpha = exp(th[1]); beta = alpha * tanh(th[2])
    delta = exp(th[3]); mu_loc = th[4]
    return alpha, beta, delta, mu_loc
end

# ------------------------------------------------------------------------------
# Discrete-Weibull PMF
# ------------------------------------------------------------------------------

function discrete_weibull_pmf!(pmf::Vector{Float64}, k::Float64, lam::Float64,
                               Dmax::Int, dt::Float64)
    surv_prev = 1.0
    @inbounds for d in 1:Dmax
        surv_curr = exp(-((d * dt) / lam)^k)
        pmf[d] = max(surv_prev - surv_curr, 1e-16)
        surv_prev = surv_curr
    end
    pmf[Dmax] += surv_prev
    s = 0.0
    @inbounds for d in 1:Dmax; s += pmf[d]; end
    inv = 1.0 / s
    @inbounds for d in 1:Dmax; pmf[d] *= inv; end
    return pmf
end

# ------------------------------------------------------------------------------
# HSMM forward-backward EM (explicit-duration, discrete-Weibull sojourn)
# ------------------------------------------------------------------------------

"""
Fit an M-state explicit-duration HSMM with Gaussian emissions to daily returns.
Returns (gamma[T,M] occupancy posterior, w_k[M], w_lam[M], P_trans[M,M],
         mu_em[M], sig_em[M]).
"""
function fit_hsmm_em!(r::Vector{Float64}; M::Int = 2, Dmax::Int = 350,
                      max_iter::Int = 25, dt::Float64 = 1.0 / 252.0)
    Tlen = length(r)

    # ---- initialize emissions (Gaussian) and duration params ----
    mu_em = zeros(M); sig_em = zeros(M)
    for i in 1:M
        mu_em[i] = 0.0007 - 0.0015 * (i - 1) / max(M - 1, 1)
        sig_em[i] = 0.007 + 0.015 * (i - 1) / max(M - 1, 1)
    end
    w_k = fill(1.5, M)
    w_lam = zeros(M)
    for i in 1:M; w_lam[i] = 1.5 - 1.2 * (i - 1) / max(M - 1, 1); end
    pi_init = fill(1.0 / M, M)
    P_trans = zeros(M, M)
    for i in 1:M, j in 1:M
        P_trans[i, j] = (i == j) ? 0.0 : 1.0 / (M - 1)
    end

    # ---- work buffers ----
    B = zeros(Tlen, M)
    dur_pmf = [zeros(Dmax) for _ in 1:M]
    a_end = zeros(Tlen, M)      # forward "ending" variable (scaled per step)
    a_star = zeros(Tlen, M)     # forward "starting" variable
    b_end = zeros(Tlen, M)      # backward "ending" variable
    b_star = zeros(Tlen, M)     # backward "starting" variable
    scale_c = ones(Tlen)
    gamma = zeros(Tlen, M)
    dur_count = [zeros(Dmax) for _ in 1:M]   # RESET every iteration
    pmf_buf = [zeros(Dmax) for _ in 1:M]

    for iter in 1:max_iter
        # ---- E-step: emission probabilities ----
        @inbounds for t in 1:Tlen, i in 1:M
            s = sig_em[i]
            B[t, i] = max(exp(-0.5 * ((r[t] - mu_em[i]) / s)^2) /
                          (sqrt(2 * PI) * s), 1e-30)
        end
        @inbounds for i in 1:M
            discrete_weibull_pmf!(dur_pmf[i], w_k[i], w_lam[i], Dmax, dt)
        end
        @inbounds for i in 1:M
            fill!(dur_count[i], 0.0)          # <-- RESET per iteration
        end

        # ---- forward recursion (scaled: product divided by per-step scale) ----
        @inbounds for t in 1:Tlen
            for i in 1:M
                if t == 1
                    a_star[1, i] = pi_init[i]
                else
                    sv = 0.0
                    for j in 1:M
                        j == i && continue
                        sv += a_end[t - 1, j] * P_trans[j, i]
                    end
                    a_star[t, i] = sv
                end
            end
            for i in 1:M
                acc = 0.0
                prod_b = 1.0
                max_d = min(t, Dmax)
                for d in 1:max_d
                    tau = t - d + 1
                    sc = (tau == t) ? 1.0 : scale_c[tau]
                    prod_b *= (B[tau, i] / sc)
                    acc += a_star[tau, i] * dur_pmf[i][d] * prod_b
                end
                a_end[t, i] = acc
            end
            ct = 0.0
            for i in 1:M; ct += a_end[t, i]; end
            scale_c[t] = ct > 1e-300 ? ct : 1.0
            inv = 1.0 / scale_c[t]
            for i in 1:M
                a_end[t, i] *= inv
                a_star[t, i] *= inv
            end
        end

        # ---- backward recursion + expected duration counts ----
        @inbounds for i in 1:M; b_end[Tlen, i] = 1.0; end
        @inbounds for t in Tlen:-1:1
            for i in 1:M
                acc = 0.0
                prod_b = 1.0
                max_d = min(Tlen - t + 1, Dmax)
                for d in 1:max_d
                    et = t + d - 1
                    prod_b *= (B[et, i] / scale_c[et])
                    term = dur_pmf[i][d] * prod_b * b_end[et, i]
                    acc += term
                    dur_count[i][d] += a_star[t, i] * term
                end
                b_star[t, i] = acc
            end
            if t > 1
                for i in 1:M
                    sv = 0.0
                    for j in 1:M
                        j == i && continue
                        sv += P_trans[i, j] * b_star[t, j]
                    end
                    b_end[t - 1, i] = sv
                end
            end
        end

        # ---- smoothed occupancy posterior gamma_t(i) via flow balance ----
        @inbounds for t in 1:Tlen
            for i in 1:M
                if t == 1
                    gamma[1, i] = a_star[1, i] * b_star[1, i]
                else
                    inflow = a_star[t, i] * b_star[t, i]
                    outflow = a_end[t - 1, i] * b_end[t - 1, i]
                    gamma[t, i] = max(gamma[t - 1, i] + inflow - outflow, 1e-12)
                end
            end
            s = 0.0
            for i in 1:M; s += gamma[t, i]; end
            inv = 1.0 / s
            for i in 1:M; gamma[t, i] *= inv; end
        end

        # ---- M-step: emissions + durations ----
        @inbounds for i in 1:M
            wsum = 0.0
            for t in 1:Tlen; wsum += gamma[t, i]; end
            msum = 0.0
            for t in 1:Tlen; msum += gamma[t, i] * r[t]; end
            mu_em[i] = msum / max(wsum, 1e-12)
            ssum = 0.0
            for t in 1:Tlen
                d = r[t] - mu_em[i]
                ssum += gamma[t, i] * d * d
            end
            sig_em[i] = sqrt(ssum / max(wsum, 1e-12) + 1e-12)
            w_k[i], w_lam[i] = _fit_discrete_weibull(dur_count[i], Dmax, dt)
        end

        # ---- M-step: transition matrix ----
        @inbounds for i in 1:M
            rowsum = 0.0
            for j in 1:M
                if i != j
                    s = 0.0
                    for t in 1:Tlen-1
                        s += a_end[t, i] * P_trans[i, j] * b_star[t + 1, j]
                    end
                    P_trans[i, j] = max(s, 1e-8)
                    rowsum += P_trans[i, j]
                end
            end
            if rowsum > 0
                inv = 1.0 / rowsum
                for j in 1:M
                    i != j && (P_trans[i, j] *= inv)
                end
            end
        end

        # ---- keep regime ordering by volatility (regime 1 = low-vol bull) ----
        order = sortperm(sig_em)
        if order != collect(1:M)
            mu_em = mu_em[order]; sig_em = sig_em[order]
            w_k = w_k[order]; w_lam = w_lam[order]
            gamma = gamma[:, order]
            P_trans = P_trans[order, order]
        end
    end

    return gamma, w_k, w_lam, P_trans, mu_em, sig_em
end

function _fit_discrete_weibull(dur_weights::Vector{Float64}, Dmax::Int, dt::Float64)
    wsum = 0.0
    for d in 1:Dmax; wsum += dur_weights[d]; end
    wsum = max(wsum, 1e-12)
    # normalized duration pmf
    w = Vector{Float64}(undef, Dmax)
    for d in 1:Dmax; w[d] = dur_weights[d] / wsum; end

    pmf_buf = zeros(Dmax)
    function nll_at(kk::Float64, ll::Float64)
        discrete_weibull_pmf!(pmf_buf, kk, ll, Dmax, dt)
        s = 0.0
        @inbounds for d in 1:Dmax
            s -= w[d] * log(max(pmf_buf[d], 1e-300))
        end
        return s
    end

    # --- 2D grid search for a robust interior initializer, then Nelder-Mead ---
    kgrid = [0.5, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 14.0]
    lgrid = [0.2, 0.4, 0.6, 0.9, 1.3, 1.8, 2.5, 3.5, 5.0, 7.0, 10.0]
    best = Inf; bk = 1.5; bl = 0.5
    for kk in kgrid, ll in lgrid
        v = nll_at(kk, ll)
        if v < best
            best = v; bk = kk; bl = ll
        end
    end
    # local refine (bounded Nelder-Mead on log params)
    theta0 = [log(bk), log(bl)]
    function negll(th::Vector{Float64})
        k = clamp(exp(th[1]), 0.2, 50.0)
        lam = clamp(exp(th[2]), 2 * dt, 40.0)
        return nll_at(k, lam)
    end
    res = optimize(negll, theta0, NelderMead(), Optim.Options(iterations = 1000))
    th = Optim.minimizer(res)
    return clamp(exp(th[1]), 0.2, 50.0), clamp(exp(th[2]), 2 * dt, 40.0)
end

end # module
