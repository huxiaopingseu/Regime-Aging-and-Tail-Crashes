# ==============================================================================
# Synthetic-data self-test for the HSMM + NIG calibration.
# Simulates a 2-regime semi-Markov process (Weibull sojourns) with Gaussian
# emissions, then runs fit_hsmm_em! and checks recovery of (k, lam).
# ==============================================================================

using Random, Statistics, Printf
include("Calibration.jl")
using .Calibration

const DT = 1.0 / 252.0

function simulate_hsmm(n_days::Int, M::Int, mu::Vector{Float64}, sig::Vector{Float64},
                       k::Vector{Float64}, lam::Vector{Float64}, P::Matrix{Float64};
                       seed::Int = 42)
    rng = MersenneTwister(seed)
    r = zeros(n_days)
    state = zeros(Int, n_days)
    s = rand(rng, 1:M)
    dur = 0
    for t in 1:n_days
        dur += 1
        state[t] = s
        r[t] = mu[s] + sig[s] * randn(rng)
        # hazard of leaving current state at this duration
        haz = 1.0 - exp(-(((dur * DT) / lam[s])^k[s] - (((dur - 1) * DT) / lam[s])^k[s]))
        if rand(rng) < haz
            # choose next state per embedded chain
            nxt = rand(rng, 1:M)
            while nxt == s
                nxt = rand(rng, 1:M)
            end
            s = nxt; dur = 0
        end
    end
    return r, state
end

function main()
    n_days = 6000
    M = 2
    mu = [0.0008, -0.0008]
    sig = [0.008, 0.020]
    k = [2.0, 1.4]          # bull aging (k>1), bear mild
    lam = [2.0, 0.6]        # bull ~2yr, bear ~0.6yr
    P = [0.0 1.0; 1.0 0.0]

    r, state = simulate_hsmm(n_days, M, mu, sig, k, lam, P)

    gamma, wk, wl, Pt, mem, sem = fit_hsmm_em!(r; M = M, Dmax = 350, max_iter = 25, dt = DT)

    println("true  k = ", k, "   lam = ", lam)
    println("fitted k = ", round.(wk, digits = 3), "   lam = ", round.(wl, digits = 3))
    println("true  mu = ", mu, "  sig = ", sig)
    println("fitted mu = ", round.(mem, digits = 5), "  sig = ", round.(sem, digits = 5))

    # regime-label agreement (low-vol regime is index 1 after ordering)
    println("\noccupancy share per regime: ",
            [round(sum(gamma[:, i]) / n_days, digits = 3) for i in 1:M])
end

main()
