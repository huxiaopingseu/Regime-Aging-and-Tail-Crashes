using Random, Statistics, Printf
include("Calibration.jl")
using .Calibration

const DT = 1.0 / 252.0

function simulate_hsmm(n_days::Int, mu, sig, k, lam, P; seed=42)
    rng = MersenneTwister(seed)
    r = zeros(n_days); state = zeros(Int, n_days)
    s = rand(rng, 1:2); dur = 0
    for t in 1:n_days
        dur += 1; state[t] = s
        r[t] = mu[s] + sig[s] * randn(rng)
        haz = 1.0 - exp(-(((dur*DT)/lam[s])^k[s] - (((dur-1)*DT)/lam[s])^k[s]))
        if rand(rng) < haz
            s = (s == 1) ? 2 : 1; dur = 0
        end
    end
    return r, state
end

r, state = simulate_hsmm(6000, [0.0008,-0.0008], [0.008,0.020], [2.0,1.4], [2.0,0.6], [0.0 1.0;1.0 0.0])
println("data: mean=", mean(r), " std=", std(r))

# manual first iteration trace
M=2; Tlen=length(r); Dmax=350
mu_em=[0.0006,-0.0005]; sig_em=[0.0075,0.0185]
w_k=fill(1.5,M); w_lam=[1.2,0.4]
pi_init=fill(0.5,M)
P_trans=[0.0 1.0;1.0 0.0]
B=zeros(Tlen,M); dur_pmf=[zeros(Dmax) for _ in 1:M]
a_end=zeros(Tlen,M); a_star=zeros(Tlen,M)
b_end=zeros(Tlen,M); b_star=zeros(Tlen,M)
scale_c=ones(Tlen); gamma=zeros(Tlen,M)
dur_count=[zeros(Dmax) for _ in 1:M]

for t in 1:Tlen, i in 1:M
    s=sig_em[i]; B[t,i]=max(exp(-0.5*((r[t]-mu_em[i])/s)^2)/(sqrt(2π)*s),1e-30)
end
for i in 1:M
    Calibration.discrete_weibull_pmf!(dur_pmf[i], w_k[i], w_lam[i], Dmax, DT)
end
println("B max=", maximum(B), " B min=", minimum(B))

# forward
for t in 1:Tlen
    for i in 1:M
        if t==1; a_star[1,i]=pi_init[i]
        else
            sv=0.0
            for j in 1:M; j==i && continue; sv += a_end[t-1,j]*P_trans[j,i]; end
            a_star[t,i]=sv
        end
    end
    for i in 1:M
        acc=0.0; prod_b=1.0
        for d in 1:min(t,Dmax)
            tau=t-d+1; prod_b*=B[tau,i]
            acc += a_star[tau,i]*dur_pmf[i][d]*prod_b
        end
        a_end[t,i]=acc
    end
    ct=0.0
    for i in 1:M; ct+=a_end[t,i]; end
    scale_c[t]=ct>1e-300 ? ct : 1.0
    inv=1.0/scale_c[t]
    for i in 1:M; a_end[t,i]*=inv; end
end
println("after forward: scale_c range=", minimum(scale_c), " .. ", maximum(scale_c))
println("a_end range=", minimum(a_end), " .. ", maximum(a_end), "  any NaN=", any(isnan, a_end))

# backward
for i in 1:M; b_end[Tlen,i]=1.0; end
for t in Tlen:-1:1
    for i in 1:M
        acc=0.0; prod_b=1.0
        for d in 1:min(Tlen-t+1,Dmax)
            et=t+d-1; prod_b *= (B[et,i]/scale_c[et])
            term=dur_pmf[i][d]*prod_b*b_end[et,i]
            acc += term; dur_count[i][d]+=a_star[t,i]*term
        end
        b_star[t,i]=acc
    end
    if t>1
        for i in 1:M
            sv=0.0
            for j in 1:M; j==i && continue; sv+=P_trans[i,j]*b_star[t,j]; end
            b_end[t-1,i]=sv
        end
    end
end
println("after backward: b_star range=", minimum(b_star), " .. ", maximum(b_star))
println("b_end range=", minimum(b_end), " .. ", maximum(b_end), " any NaN=", any(isnan, b_end))
println("dur_count sums=", [sum(dur_count[i]) for i in 1:M])

for t in 1:Tlen
    for i in 1:M
        if t==1; gamma[1,i]=a_star[1,i]*b_star[1,i]
        else
            inflow=a_star[t,i]*b_star[t,i]; outflow=a_end[t-1,i]*b_end[t-1,i]
            gamma[t,i]=max(gamma[t-1,i]+inflow-outflow,1e-12)
        end
    end
    s=0.0; for i in 1:M; s+=gamma[t,i]; end
    inv=1.0/s; for i in 1:M; gamma[t,i]*=inv; end
end
println("gamma range=", minimum(gamma), " .. ", maximum(gamma), " any NaN=", any(isnan, gamma))
println("occupancy shares=", [sum(gamma[:,i])/Tlen for i in 1:M])
