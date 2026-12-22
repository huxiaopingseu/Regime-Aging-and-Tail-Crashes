# ==============================================================================
# Backtest driver: rolling out-of-sample comparison of the five strategies.
# ==============================================================================

using DelimitedFiles, Printf, Statistics
include("Backtest.jl")
using .Backtest

function main()
    data_dir = "/home/xiaoping/Regime Aging and Tail Crashes/data"
    outdir = "/home/xiaoping/Regime Aging and Tail Crashes/output"
    mkpath(outdir)
    csv = joinpath(data_dir, "sp500_daily.csv")
    if !isfile(csv)
        println("ERROR: $csv not found.")
        return
    end
    d = readdlm(csv, ',', skipstart = 1)
    dates = [string(dd[1]) for dd in eachrow(d)]
    close = Float64[dd[2] for dd in eachrow(d)]
    r = diff(log.(close))
    dates = dates[2:end]
    println("backtest on ", length(r), " returns, ", dates[1], " -> ", dates[end])

    win = 1512
    models = [(:semi_nig, "Semi-Markov NIG"),
              (:semi_gbm, "Semi-Markov GBM"),
              (:markov_nig, "Markov NIG"),
              (:single_nig, "Single-Regime NIG"),
              (:buyhold, "Buy-and-Hold")]

    metrics = Any[]
    for (sym, name) in models
        println("  running $name ...")
        res = run_backtest(r, close; model = sym, rho = 4.0, win = 1512,
                           rebal = 63, cost = 5e-4)
        rets = Float64.(res.returns)
        turns = Float64.(res.turnover)
        cum = cumprod(1.0 .+ rets)
        sh = sharpe(rets); so = sortino(rets); mdd = max_drawdown(cum)
        ann = cum[end]^(252.0 / length(rets)) - 1.0
        vol = std(rets) * sqrt(252.0)
        tmean = mean(turns)
        ce = (mean((1.0 .+ rets).^(1.0 - 4.0)))^(1.0 / (1.0 - 4.0)) - 1.0
        ce_ann = (1.0 + ce)^252 - 1.0
        push!(metrics, (name, sh, so, mdd, ann, vol, tmean, ce_ann))
        # strategy return at loop index t is realized on day t+1 -> dates[win+1:end]
        writedlm(joinpath(outdir, "backtest_$(sym).csv"),
                 hcat(dates[win+1:end], rets), ',')
    end

    println("\n" * "="^112)
    println("OUT-OF-SAMPLE PERFORMANCE (6y rolling, quarterly recalibration, 5bps cost)")
    println("="^112)
    @printf("%-18s | %8s | %8s | %9s | %9s | %9s | %9s | %9s\n",
            "Strategy", "Sharpe", "Sortino", "MaxDD", "Ann.Ret", "Ann.Vol", "Turnover", "CER(ann)")
    println("-"^112)
    for m in metrics
        @printf("%-18s | %8.3f | %8.3f | %9.3f | %9.3f | %9.3f | %9.3f | %9.3f\n",
                m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8])
    end
    println("="^112)

    open(joinpath(outdir, "backtest_metrics.csv"), "w") do io
        println(io, "strategy,sharpe,sortino,max_drawdown,annual_return,annual_vol,turnover,cer_annual")
        for m in metrics
            println(io, "$(m[1]),$(m[2]),$(m[3]),$(m[4]),$(m[5]),$(m[6]),$(m[7]),$(m[8])")
        end
    end
    println("metrics written to $outdir/backtest_metrics.csv")
end

main()
