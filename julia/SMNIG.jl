# ==============================================================================
# Semi-Markov Modulated NIG Asset Allocation -- Core module
# Regime Aging and Tail Crashes (Mathematical Finance target)
#
# Performance-oriented Julia implementation. Hot loops are written to avoid
# dynamic allocation (pre-allocated buffers, @inbounds, no closures in inner
# loops). NIG special functions use the scaled Bessel K (besselkx) to avoid
# underflow on extreme crash-day returns.
# ==============================================================================

module SMNIG

using SpecialFunctions      # besselk, besselkx
using FastGaussQuadrature   # gausslegendre, gausslaguerre
using LinearAlgebra
using Printf

export RegimeParams, ModelConfig, NIGQuadrature,
       nig_levy_density, nig_pdf, nig_logpdf,
       build_quadrature!, eval_nig_integrals!,
       hazard_rate, discrete_weibull_pmf,
       solve_pide!, alloc_benchmark

const PI = π

# ------------------------------------------------------------------------------
# Parameter structs (isbits -> stack allocated, zero dynamic allocation)
# ------------------------------------------------------------------------------

"""Per-regime market parameters. All fields Float64 (isbits, no alloc)."""
struct RegimeParams
    r::Float64           # risk-free rate (annualized)
    mu::Float64          # risky-asset drift (annualized)
    alpha::Float64       # NIG tail-decay parameter, alpha > |beta|
    beta::Float64        # NIG skewness parameter
    delta::Float64       # NIG scale parameter (annualized)
    k::Float64           # Weibull shape of sojourn time (k>1 => IFR/aging)
    lam::Float64         # Weibull scale of sojourn time (years)
end

"""Model configuration: horizon, risk aversion, regimes, transition kernel."""
struct ModelConfig
    T::Float64
    rho::Float64
    regimes::Vector{RegimeParams}
    P_trans::Matrix{Float64}     # embedded-chain transition probabilities, p_ii=0
    gamma_jump::Matrix{Float64}  # gamma[i,j] = pct jump on i->j transition (> -1)
    gamma_slope::Matrix{Float64} # d gamma[i,j]/du (age-dependent jump size)
end

"""Pre-computed NIG quadrature weights (built once per regime, reused in hot loop)."""
struct NIGQuadrature
    sigma_eps_sq::Float64          # small-jump equivalent diffusion variance
    zr::Vector{Float64}            # right-tail quadrature nodes (z > eps)
    ezr::Vector{Float64}           # exp(z)-1 for right-tail nodes (precomputed)
    wr::Vector{Float64}            # right-tail effective weights
    zl::Vector{Float64}            # left-tail quadrature nodes (z < -eps)
    ezl::Vector{Float64}           # exp(z)-1 for left-tail nodes (precomputed)
    wl::Vector{Float64}            # left-tail effective weights
end

# ------------------------------------------------------------------------------
# NIG density and Lévy measure
# ------------------------------------------------------------------------------

"""NIG Lévy measure density ν(z) at a single point z."""
@inline function nig_levy_density(alpha::Float64, beta::Float64, delta::Float64, z::Float64)
    az = abs(z)
    az == 0.0 && return 0.0
    return (delta * alpha / (PI * az)) * exp(beta * z) * besselk(1, alpha * az)
end

"""NIG log-density at daily log-return x (params already time-scaled)."""
@inline function nig_logpdf(x::Float64, alpha::Float64, beta::Float64,
                            delta::Float64, mu_loc::Float64)
    dx = x - mu_loc
    arg = sqrt(delta * delta + dx * dx)
    gamma = sqrt(alpha * alpha - beta * beta)
    # besselkx(1,z) = exp(z)*K_1(z) avoids underflow for large arg
    log_k1 = log(besselkx(1, alpha * arg)) - alpha * arg
    return log(alpha * delta / PI) + delta * gamma + beta * dx + log_k1 - log(arg)
end

"""NIG probability density at x (for plotting)."""
@inline function nig_pdf(x::Float64, alpha::Float64, beta::Float64,
                         delta::Float64, mu_loc::Float64)
    return exp(nig_logpdf(x, alpha, beta, delta, mu_loc))
end

# ------------------------------------------------------------------------------
# Weibull hazard and discrete-Weibull PMF
# ------------------------------------------------------------------------------

"""Instantaneous transition hazard from i to j given current age u (years)."""
@inline function hazard_rate(pij::Float64, k::Float64, lam::Float64, u::Float64)
    if k > 1.0
        u == 0.0 && return 0.0
        return pij * (k / lam) * (u / lam)^(k - 1.0)
    elseif k == 1.0
        return pij / lam                      # exponential: constant hazard
    else
        # k < 1: integrable singularity at u=0; regularize
        us = max(u, 1e-6)
        return pij * (k / lam) * (us / lam)^(k - 1.0)
    end
end

"""Discrete-Weibull PMF over durations d=1..Dmax (right-censored at Dmax)."""
function discrete_weibull_pmf!(pmf::Vector{Float64}, k::Float64, lam::Float64,
                               Dmax::Int, dt::Float64)
    surv_prev = 1.0
    @inbounds for d in 1:Dmax
        surv_curr = exp(-((d * dt) / lam)^k)
        pmf[d] = max(surv_prev - surv_curr, 1e-16)
        surv_prev = surv_curr
    end
    pmf[Dmax] += surv_prev           # right-censor tail mass
    s = 0.0
    @inbounds for d in 1:Dmax
        s += pmf[d]
    end
    inv = 1.0 / s
    @inbounds for d in 1:Dmax
        pmf[d] *= inv
    end
    return pmf
end

# ------------------------------------------------------------------------------
# Asmussen-Rosiński + Gauss-Laguerre hybrid quadrature (built once per regime)
# ------------------------------------------------------------------------------

"""
Build the small-jump diffusion variance σ_ε² (|z|<ε) and the left/right
Gauss-Laguerre weights for |z|≥ε.  ε = 1e-3, 32 GL nodes -> machine precision.
"""
function build_quadrature(alpha::Float64, beta::Float64, delta::Float64;
                          eps::Float64 = 1e-3, n_gl::Int = 32)
    # --- small-jump variance: ∫_{|z|<eps} z^2 ν(z) dz (16-pt Gauss-Legendre) ---
    xl, wl = gausslegendre(16)
    sigma_sq = 0.0
    half = 0.5 * (eps - 1e-12)
    mid = 0.5 * (eps + 1e-12)
    @inbounds for k in 1:16
        zp = mid + half * xl[k]
        zn = -zp
        sigma_sq += half * wl[k] * zp * zp *
                    (nig_levy_density(alpha, beta, delta, zp) +
                     nig_levy_density(alpha, beta, delta, zn))
    end

    # --- tail quadrature ---
    y, w = gausslaguerre(n_gl)
    rate_r = alpha - beta          # right-tail decay rate
    rate_l = alpha + beta          # left-tail decay rate
    zr = Vector{Float64}(undef, n_gl)
    ezr = Vector{Float64}(undef, n_gl)
    wr = Vector{Float64}(undef, n_gl)
    zl = Vector{Float64}(undef, n_gl)
    ezl = Vector{Float64}(undef, n_gl)
    wl2 = Vector{Float64}(undef, n_gl)
    @inbounds for k in 1:n_gl
        zr[k] = eps + y[k] / rate_r
        zl[k] = -eps - y[k] / rate_l
        ezr[k] = exp(zr[k]) - 1.0
        ezl[k] = exp(zl[k]) - 1.0
        # effective weight = w_k * exp(y_k) * ν(z_k) * dz/dy
        wr[k] = w[k] * exp(y[k]) * nig_levy_density(alpha, beta, delta, zr[k]) / rate_r
        wl2[k] = w[k] * exp(y[k]) * nig_levy_density(alpha, beta, delta, zl[k]) / rate_l
    end
    return NIGQuadrature(sigma_sq, zr, ezr, wr, zl, ezl, wl2)
end

# ------------------------------------------------------------------------------
# NIG utility-jump integrals  I(π) and I'(π)   (hot loop, zero alloc)
# ------------------------------------------------------------------------------

"""
Evaluate I(π) = ∫[(1+π(e^z-1))^{1-ρ} - 1 - (1-ρ)π(e^z-1)] ν(dz)
and its derivative I'(π).  Results written into out[1], out[2].
"""
function eval_nig_integrals!(out::Vector{Float64}, q::NIGQuadrature,
                             rho::Float64, pi_val::Float64)
    # small-jump (diffusion-equivalent) part
    I = -0.5 * rho * (1.0 - rho) * pi_val * pi_val * q.sigma_eps_sq
    dI = -rho * pi_val * q.sigma_eps_sq

    # right tail
    @inbounds for k in eachindex(q.zr)
        ez = q.ezr[k]
        base = 1.0 + pi_val * ez
        I += q.wr[k] * (base^(1.0 - rho) - 1.0 - (1.0 - rho) * pi_val * ez)
        dI += q.wr[k] * (base^(-rho) - 1.0) * ez
    end
    # left tail
    @inbounds for k in eachindex(q.zl)
        ez = q.ezl[k]
        base = max(1.0 + pi_val * ez, 1e-14)
        I += q.wl[k] * (base^(1.0 - rho) - 1.0 - (1.0 - rho) * pi_val * ez)
        dI += q.wl[k] * (base^(-rho) - 1.0) * ez
    end
    out[1] = I
    out[2] = dI
    return out
end

# ------------------------------------------------------------------------------
# Solver: coupled HJB-PIDE along characteristics with exponential integrator
# ------------------------------------------------------------------------------

"""
Solve the coupled HJB-PIDE for the opportunity-set multipliers g_i(t,u) and the
optimal risky weight π_i*(t,u), backward in time along characteristics u-t=const.

Returns (u_grid, pi_opt[M, Nu+1], g_val[M, Nu+1]) at t=0.
"""
function solve_pide!(cfg::ModelConfig; Nt::Int = 250, U_max::Float64 = 4.0)
    M = length(cfg.regimes)
    dt = cfg.T / Nt
    Nu_target = ceil(Int, U_max / dt)
    Nu_total = Nu_target + Nt

    # pre-build quadrature per regime
    quads = [build_quadrature(cfg.regimes[i].alpha, cfg.regimes[i].beta,
                              cfg.regimes[i].delta) for i in 1:M]

    g_next = ones(Float64, M, Nu_total + 1)
    g_curr = ones(Float64, M, Nu_total + 1)
    pi_opt_t0 = zeros(Float64, M, Nu_target + 1)
    g_t0 = zeros(Float64, M, Nu_target + 1)

    outI = Vector{Float64}(undef, 2)   # scratch buffer for integrals
    # pre-allocated per-state scratch (avoids allocation in the inner loop)
    g_ratio = Vector{Float64}(undef, M)
    hij = Vector{Float64}(undef, M)
    gamij = Vector{Float64}(undef, M)
    rho = cfg.rho

    # backward in time
    for n in (Nt - 1):-1:0
        # at time t_n we need g at u up to (Nu_target + Nt - n - 1) grid points
        max_m = Nu_target + (Nt - n - 1)
        for m in 0:max_m
            u_m = m * dt
            idx_m = m + 1
            idx_next = m + 2
            for i in 1:M
                reg = cfg.regimes[i]
                q = quads[i]
                # admissible compact interval [pi_min, pi_max]
                pi_min = 0.0
                pi_max = 1.0
                for j in 1:M
                    j == i && continue
                    gam = cfg.gamma_jump[i, j] + cfg.gamma_slope[i, j] * u_m
                    if gam < 0.0
                        pi_max = min(pi_max, -1.0 / gam - 1e-4)
                    elseif gam > 0.0
                        pi_min = max(pi_min, -1.0 / gam + 1e-4)
                    end
                end

                # FOC residual (bisection on [pi_min, pi_max])
                for j in 1:M
                    if j == i
                        g_ratio[j] = 0.0; hij[j] = 0.0; gamij[j] = 0.0
                    else
                        g_ratio[j] = g_next[j, 1] / g_next[i, idx_next]
                        hij[j] = hazard_rate(cfg.P_trans[i, j], reg.k, reg.lam, u_m)
                        gamij[j] = cfg.gamma_jump[i, j] + cfg.gamma_slope[i, j] * u_m
                    end
                end

                # bracket sign of FOC to select the optimum
                f_low = _foc(pi_min, q, rho, reg.mu - reg.r, M, i, hij, gamij, g_ratio, outI)
                f_high = _foc(pi_max, q, rho, reg.mu - reg.r, M, i, hij, gamij, g_ratio, outI)
                pi_star = if f_low <= 0.0
                    pi_min
                elseif f_high >= 0.0
                    pi_max
                else
                    # bisection
                    a = pi_min; b = pi_max; fa = f_low
                    for _ in 1:80
                        c = 0.5 * (a + b)
                        fc = _foc(c, q, rho, reg.mu - reg.r, M, i, hij, gamij, g_ratio, outI)
                        if fa * fc <= 0.0
                            b = c
                        else
                            a = c; fa = fc
                        end
                        abs(b - a) < 1e-12 && break
                    end
                    0.5 * (a + b)
                end

                # effective growth rate Psi_i and source term S_i
                eval_nig_integrals!(outI, q, rho, pi_star)
                I_star = outI[1]
                h_sum = 0.0; gam_h_sum = 0.0; source = 0.0
                for j in 1:M
                    j == i && continue
                    h_sum += hij[j]
                    gam_h_sum += hij[j] * gamij[j]
                    source += hij[j] * (1.0 + pi_star * gamij[j])^(1.0 - rho) * g_next[j, 1]
                end
                Psi = (1.0 - rho) * (reg.r + pi_star * (reg.mu - reg.r - gam_h_sum)) +
                      I_star - h_sum

                ef = exp(Psi * dt)
                phi1 = abs(Psi * dt) < 1e-8 ? (dt * (1.0 + 0.5 * Psi * dt)) : ((ef - 1.0) / Psi)
                g_curr[i, idx_m] = g_next[i, idx_next] * ef + source * phi1

                if n == 0 && m <= Nu_target
                    pi_opt_t0[i, idx_m] = pi_star
                    g_t0[i, idx_m] = g_curr[i, idx_m]
                end
            end
        end
        g_next .= g_curr
    end

    u_grid = collect(0:Nu_target) .* dt
    return u_grid, pi_opt_t0, g_t0
end

# First-order-condition residual (pure function, no allocation in hot loop).
@inline function _foc(pi_c::Float64, q::NIGQuadrature, rho::Float64,
                      mu_minus_r::Float64, M::Int, i::Int,
                      hij::Vector{Float64}, gamij::Vector{Float64},
                      g_ratio::Vector{Float64}, outI::Vector{Float64})
    eval_nig_integrals!(outI, q, rho, pi_c)
    res = mu_minus_r + outI[2]
    @inbounds for j in 1:M
        j == i && continue
        res += hij[j] * gamij[j] *
               (g_ratio[j] * (1.0 + pi_c * gamij[j])^(-rho) - 1.0)
    end
    return res
end

end # module
