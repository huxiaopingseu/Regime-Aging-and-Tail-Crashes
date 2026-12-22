# ==============================================================================
# Main calibration driver: load S&P 500 daily data, run two-stage HSMM + NIG
# calibration, write parameter table (CSV) + regime posterior (CSV) + figure data.
# ==============================================================================

using DelimitedFiles, Printf, Statistics
include("Calibration.jl")
using .Calibration

const DT = 1.0 / 252.0

function load_sp500(path::String)
    data = readdlm(path, ',', skipstart = 1)
    dates = [string(d[1]) for d in eachrow(data)]
    close = Float64[d[2] for d in eachrow(data)]
    # log returns
    r = diff(log.(close))
    return dates[2:end], r
end

function main()
    data_dir = "/home/xiaoping/Regime Aging and Tail Crashes/data"
    csv = joinpath(data_dir, "sp500_daily.csv")
    if !isfile(csv)
        println("ERROR: $csv not found. Run fetch_sp500.py first.")
        return
    end
    dates, r = load_sp500(csv)
    println("loaded ", length(r), " daily log-returns from ", dates[1], " to ", dates[end])

    for M in (2, 3)
        println("\n" * "="^90)
        println("HSMM + NIG two-stage calibration, M = $M regimes")
        println("="^90)
        gamma, w_k, w_lam, P_trans, mu_em, sig_em =
            fit_hsmm_em!(copy(r); M = M, Dmax = 2000, max_iter = 25, dt = DT)

        # ---- stage 2: weighted NIG MLE per regime ----
        alpha = zeros(M); beta = zeros(M); delta = zeros(M); mu_loc = zeros(M)
        for i in 1:M
            a, b, d, m = fit_weighted_nig(copy(r), vec(gamma[:, i]))
            alpha[i] = a; beta[i] = b; delta[i] = d / DT; mu_loc[i] = m / DT
        end

        # ---- report (annualized) ----
        println("\n  Regime |  Weibull k   Weibull lam(yr) |  NIG alpha   NIG beta   ann.delta   ann.mu_loc")
        println("  " * "-"^86)
        for i in 1:M
            @printf("  %6d |  %9.4f  %9.4f      |  %9.4f  %9.4f  %9.4f  %9.4f\n",
                    i, w_k[i], w_lam[i], alpha[i], beta[i], delta[i], mu_loc[i])
        end
        println("  transition matrix P (embedded):")
        for i in 1:M
            println("    ", join([@sprintf("%.3f", P_trans[i, j]) for j in 1:M], "  "))
        end

        # ---- transition jump calibration (gamma_ij) ----
        println("\n  transition-jump calibration:")
        hard = [argmax(gamma[t, :]) for t in 1:length(r)]
        # regime age vector: duration (days) since last switch
        age_vec = zeros(Int, length(r))
        age_vec[1] = 1
        for t in 2:length(r)
            age_vec[t] = hard[t] == hard[t-1] ? age_vec[t-1] + 1 : 1
        end
        for i in 1:M, j in 1:M
            i == j && continue
            idx = [t for t in 2:length(r) if hard[t-1] == i && hard[t] == j]
            if !isempty(idx)
                gam = mean(exp(r[t]) - 1.0 for t in idx)
                # age (years) of the EXITED regime i, i.e. age_vec[t-1]
                ages = [age_vec[t-1] * DT for t in idx]
                @printf("    %d->%d: gamma=%.4f  (n=%d switches, mean exit age=%.2f yr)\n",
                        i, j, gam, length(idx), mean(ages))
            end
        end

        # ---- write regime posterior + params ----
        outdir = data_dir
        writedlm(joinpath(outdir, "regime_posterior_M$M.csv"), gamma, ',')
        params = [w_k w_lam alpha beta delta mu_loc]
        writedlm(joinpath(outdir, "calibration_M$M.csv"),
                 ["k" "lam" "alpha" "beta" "delta_ann" "mu_loc_ann"; params], ',')
        writedlm(joinpath(outdir, "P_trans_M$M.csv"), P_trans, ',')
        println("  wrote regime_posterior_M$M.csv, calibration_M$M.csv, P_trans_M$M.csv")
    end
end

main()
