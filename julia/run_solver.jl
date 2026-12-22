# ==============================================================================
# PIDE solver driver: build the two-regime semi-Markov NIG model from the
# calibrated parameters (or a sensible default), solve the coupled HJB-PIDE,
# and write the optimal-allocation-vs-age curves + sensitivity sweeps to CSV.
# ==============================================================================

using DelimitedFiles, Printf, Statistics
include("SMNIG.jl")
using .SMNIG

function main()
    outdir = "/home/xiaoping/Regime Aging and Tail Crashes/output"
    mkpath(outdir)

    # ---- two-regime calibration from the Pagan-Sossounov stage (fallback to defaults) ----
    calib = joinpath("/home/xiaoping/Regime Aging and Tail Crashes/data", "calibration_primary.csv")
    if isfile(calib)
        d = readdlm(calib, ',', skipstart = 1)
        # columns: regime, weibull_k, weibull_lam, mean_dur, std_dur, nig_alpha, nig_beta, nig_delta_ann, nig_mu_ann
        bull_k  = d[1, 2];  bull_lam  = d[1, 3]
        bull_a  = d[1, 6];  bull_b    = d[1, 7]; bull_d = d[1, 8]; bull_m = d[1, 9]
        bear_k  = d[2, 2];  bear_lam  = d[2, 3]
        bear_a  = d[2, 6];  bear_b    = d[2, 7]; bear_d = d[2, 8]; bear_m = d[2, 9]
        # annualized drift = mu_loc + delta*beta/sqrt(alpha^2-beta^2)
        bull_mu = bull_m + bull_d * bull_b / sqrt(bull_a^2 - bull_b^2)
        bear_mu = bear_m + bear_d * bear_b / sqrt(bear_a^2 - bear_b^2)
        println("using calibrated params (Pagan-Sossounov):")
        @printf("  bull: k=%.3f lam=%.3f alpha=%.2f beta=%.2f delta=%.3f mu=%.4f\n",
                bull_k, bull_lam, bull_a, bull_b, bull_d, bull_mu)
        @printf("  bear: k=%.3f lam=%.3f alpha=%.2f beta=%.2f delta=%.3f mu=%.4f\n",
                bear_k, bear_lam, bear_a, bear_b, bear_d, bear_mu)
    else
        println("calibration file not found; using default parameters")
        bull_k, bull_lam, bull_a, bull_b, bull_d, bull_mu = 2.2, 2.5, 18.0, -2.5, 0.25, 0.14
        bear_k, bear_lam, bear_a, bear_b, bear_d, bear_mu = 1.5, 0.8, 12.0, -6.5, 0.55, 0.03
    end

    bull = RegimeParams(0.02, bull_mu, bull_a, bull_b, bull_d, bull_k, bull_lam)
    bear = RegimeParams(0.01, bear_mu, bear_a, bear_b, bear_d, bear_k, bear_lam)

    P_trans = [0.0 1.0; 1.0 0.0]
    # bull->bear crash jump -5.2%, bear->bull recovery +1.5% (from transition-jump calibration)
    gamma_jump = [0.0 -0.052; 0.015 0.0]
    gamma_slope = [0.0 0.0; 0.0 0.0]   # constant jump size (age-dependent slope is a robustness extension)

    # ---- base case ----
    println("\nsolving coupled HJB-PIDE (base case rho=4)...")
    cfg = ModelConfig(1.0, 4.0, [bull, bear], P_trans, gamma_jump, gamma_slope)
    u_grid, pi_opt, g_val = solve_pide!(cfg; Nt = 250, U_max = 8.0)

    # write allocation curves
    open(joinpath(outdir, "allocation_base.csv"), "w") do io
        println(io, "u,bull_pi,bear_pi,bull_hazard12")
        for (k, u) in enumerate(u_grid)
            h12 = hazard_rate(P_trans[1, 2], bull_k, bull_lam, u)
            println(io, "$u,$(pi_opt[1,k]),$(pi_opt[2,k]),$h12")
        end
    end
    println("  base-case allocation curve written")
    @printf("  pi_1*(0,0)=%.4f  pi_1*(0,4)=%.4f  pi_2*(0,0)=%.4f  pi_2*(0,4)=%.4f\n",
            pi_opt[1, 1], pi_opt[1, end], pi_opt[2, 1], pi_opt[2, end])

    # ---- Markov degeneracy check (k=1 => flat curves) ----
    println("\nMarkov degeneracy check (k=1)...")
    bull1 = RegimeParams(0.02, bull_mu, bull_a, bull_b, bull_d, 1.0, bull_lam)
    bear1 = RegimeParams(0.01, bear_mu, bear_a, bear_b, bear_d, 1.0, bear_lam)
    cfg1 = ModelConfig(1.0, 4.0, [bull1, bear1], P_trans, gamma_jump, gamma_slope)
    _, pi1, _ = solve_pide!(cfg1; Nt = 250, U_max = 8.0)
    flatness = maximum(abs.(pi1[1, :] .- pi1[1, 1]))
    @printf("  bull-curve flatness (max |pi(u)-pi(0)|) = %.3e\n", flatness)

    # ---- sensitivity: risk aversion ----
    println("\nsensitivity sweep: risk aversion rho...")
    open(joinpath(outdir, "sens_rho.csv"), "w") do io
        println(io, "rho,bull_pi_u0,bull_pi_u8,bear_pi_u0")
        for rho in [2.0, 3.0, 4.0, 6.0, 8.0]
            cfg_r = ModelConfig(1.0, rho, [bull, bear], P_trans, gamma_jump, gamma_slope)
            _, pr, _ = solve_pide!(cfg_r; Nt = 150, U_max = 8.0)
            println(io, "$rho,$(pr[1,1]),$(pr[1,end]),$(pr[2,1])")
        end
    end

    # ---- sensitivity: Weibull shape (aging strength) ----
    println("sensitivity sweep: Weibull shape k1 (bull)...")
    open(joinpath(outdir, "sens_k.csv"), "w") do io
        println(io, "k1,bull_pi_u0,bull_pi_u8,deleveraging_pct")
        for k1 in [1.0, 1.5, 2.0, 2.5, 3.0]
            b = RegimeParams(0.02, bull_mu, bull_a, bull_b, bull_d, k1, bull_lam)
            cfg_k = ModelConfig(1.0, 4.0, [b, bear], P_trans, gamma_jump, gamma_slope)
            _, pk, _ = solve_pide!(cfg_k; Nt = 150, U_max = 8.0)
            dlev = (pk[1, 1] - pk[1, end]) / pk[1, 1] * 100
            println(io, "$k1,$(pk[1,1]),$(pk[1,end]),$dlev")
        end
    end

    # ---- sensitivity: NIG skewness beta (bull tail aversion) ----
    println("sensitivity sweep: NIG skewness beta1 (bull)...")
    open(joinpath(outdir, "sens_beta.csv"), "w") do io
        println(io, "beta1,bull_pi_u0,bull_pi_u8")
        for b1 in [-2.0, -5.0, -8.0, -12.0, -16.0]
            # vary bull's beta; alpha fixed at calibrated value (margin alpha>|beta| holds)
            bu = RegimeParams(0.02, bull_mu, 30.0, b1, 0.8, bull_k, bull_lam)
            cfg_b = ModelConfig(1.0, 4.0, [bu, bear], P_trans, gamma_jump, gamma_slope)
            _, pb, _ = solve_pide!(cfg_b; Nt = 150, U_max = 8.0)
            println(io, "$b1,$(pb[1,1]),$(pb[1,end])")
        end
    end

    # ---- sensitivity: transition jump size ----
    println("sensitivity sweep: bull->bear jump gamma12...")
    open(joinpath(outdir, "sens_gamma.csv"), "w") do io
        println(io, "gamma12,bull_pi_u0,bull_pi_u8")
        for g12 in [0.0, -0.04, -0.08, -0.12, -0.16]
            gj = [0.0 g12; 0.04 0.0]
            cfg_g = ModelConfig(1.0, 4.0, [bull, bear], P_trans, gj, gamma_slope)
            _, pg, _ = solve_pide!(cfg_g; Nt = 150, U_max = 8.0)
            println(io, "$g12,$(pg[1,1]),$(pg[1,end])")
        end
    end

    println("\nall solver outputs written to $outdir")
end

main()
