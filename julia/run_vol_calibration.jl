# ==============================================================================
# Primary (Pagan-Sossounov bull/bear) calibration driver.
# ==============================================================================

using DelimitedFiles, Printf, Statistics
include("VolCalibration.jl")
using .VolCalibration

const DT = 1.0 / 252.0

function load_sp500(path::String)
    data = readdlm(path, ',', skipstart = 1)
    dates = [string(d[1]) for d in eachrow(data)]
    close = Float64[d[2] for d in eachrow(data)]
    r = diff(log.(close))
    return dates[2:end], r, close
end

function main()
    data_dir = "/home/xiaoping/Regime Aging and Tail Crashes/data"
    csv = joinpath(data_dir, "sp500_daily.csv")
    dates, r, close = load_sp500(csv)
    println("loaded ", length(r), " returns, ", dates[1], " -> ", dates[end])

    state = classify_regimes(close; thresh = 0.20, minphase = 90)
    # state is indexed by price day (length Tlen); align to returns (length Tlen-1)
    state = state[2:end]
    n1 = count(==(1), state); n2 = count(==(2), state)
    println("Pagan-Sossounov bull/bear (20% threshold):")
    println("  bull days: ", n1, " (", round(100 * n1 / length(r), digits = 1), "%)")
    println("  bear days: ", n2, " (", round(100 * n2 / length(r), digits = 1), "%)")

    # Weibull durations
    wd = fit_weibull_durations(state, DT)
    println("\nWeibull sojourn durations (annualized):")
    println("  Regime |      k       lam(yr)    mean(yr)   std(yr)")
    for i in 1:length(wd)
        @printf("  %6d |  %8.4f   %8.4f   %8.3f   %8.3f\n", i, wd[i][1], wd[i][2], wd[i][3], wd[i][4])
    end

    # NIG per regime
    println("\nNIG per regime (annualized):")
    println("  Regime |   alpha      beta      delta      mu_loc    ann.mean")
    nig = Vector{Tuple{Float64,Float64,Float64,Float64}}(undef, 2)
    for i in 1:2
        rr = r[state .== i]
        a, b, d, m = fit_nig(rr, DT)
        nig[i] = (a, b, d, m)
        mean_ann = (m + d * b / sqrt(a^2 - b^2))
        @printf("  %6d |  %8.4f  %8.4f  %8.4f  %8.4f  %8.4f\n", i, a, b, d, m, mean_ann)
    end

    # transition jumps
    tj = transition_jumps(r, state, DT)
    println("\nTransition jumps gamma_ij (pct) and exit ages:")
    for key in sort(collect(keys(tj)))
        g, n, a = tj[key]
        @printf("  %d->%d : gamma=%.4f  (n=%d, mean exit age=%.2f yr)\n", key[1], key[2], g, n, a)
    end

    # write outputs
    open(joinpath(data_dir, "regime_state.csv"), "w") do io
        println(io, "date,state")
        for t in 1:length(r)
            println(io, "$(dates[t]),$(state[t])")
        end
    end
    open(joinpath(data_dir, "calibration_primary.csv"), "w") do io
        println(io, "regime,weibull_k,weibull_lam,mean_dur,std_dur,nig_alpha,nig_beta,nig_delta_ann,nig_mu_ann")
        for i in 1:2
            println(io, "$i,$(wd[i][1]),$(wd[i][2]),$(wd[i][3]),$(wd[i][4]),$(nig[i][1]),$(nig[i][2]),$(nig[i][3]),$(nig[i][4])")
        end
    end
    println("\nwrote regime_state.csv, calibration_primary.csv")
end

main()
