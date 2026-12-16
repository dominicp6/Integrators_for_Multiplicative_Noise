#=
Section 5.1 (Figure 2): one-dimensional potentials, histogram error of long trajectories.

Usage (from the repository root):

    julia --project=. -t auto experiments/section_5_1_one_dimension.jl [options]

Options:
    --potential  quadratic,quartic,double_well | all     (default: all)
    --method     EM,LMd,LMt,RK4_W2Ito1,PVD2_MT2,PVD2_W2Ito1 | all   (default: all)
    --out        output directory                          (default: results, or results_quick with --quick)
    --quick      tiny smoke-test run (T = 1e3, 2 repeats, 3 stepsizes) — seconds, NOT paper accuracy

Paper settings: T = 5e7, 12 independent trajectories, stepsizes 10^-2 · 10^(0.1 k),
k = 0, …, n_method - 1 (n_method is the number of stable stepsizes plotted in the paper),
30 bins on [-5, 5], σ = 1. One (potential, method) pair at T = 5e7 needs many CPU-hours
(~2.4e10 steps per repeat): run them as separate cluster jobs (see "Running on a cluster" in README.md).

Writes  <out>/fig2_1D/<potential>/<method>.csv      (stepsize,mean,std,max,min)
        <out>/fig2_1D/<potential>/raw/<method>.csv  (stepsize × repeat errors)
For LMt the stepsize column is the effective stepsize h' = h⟨dt/dτ⟩.
=#
using IntegratorsForMultiplicativeNoise

const POTENTIALS = Dict(
    "quadratic"   => (V=q2Potential, D=Dcosperturb1D),   # x²/2,           3/2 + cos(x)/2
    "quartic"     => (V=q4Potential, D=Dcosperturb1D),   # x⁴/4,           3/2 + cos(x)/2
    "double_well" => (V=softWell1D,  D=DexpSoftWell1D),  # x²/2+sin(1+3x), exp(V(x)/4)
)

const METHODS = Dict(
    "EM"          => (integrator=euler_maruyama1D,             noise=nothing,   time_transform=false),
    "LMd"         => (integrator=lmd_1D, noise=nothing,   time_transform=false),
    "LMt"         => (integrator=leimkuhler_matthews1D,        noise=nothing,   time_transform=true),
    "RK4_W2Ito1"  => (integrator=rk4_1D,           noise=W2Ito1_1D, time_transform=false),
    "PVD2_MT2"    => (integrator=pvd2_1D,               noise=MT2_1D,    time_transform=false),
    "PVD2_W2Ito1" => (integrator=pvd2_1D,               noise=W2Ito1_1D, time_transform=false),
)

# Number of stepsizes (from 10^-2 in factors of 10^0.1) in the paper's Figure 2,
# i.e. up to the largest stepsize at which the method was stable.
const NUM_STEPSIZES = Dict(
    "quadratic"   => Dict("EM"=>20, "LMd"=>20, "LMt"=>23, "RK4_W2Ito1"=>20, "PVD2_MT2"=>20, "PVD2_W2Ito1"=>20),
    "quartic"     => Dict("EM"=>10, "LMd"=>12, "LMt"=>15, "RK4_W2Ito1"=>12, "PVD2_MT2"=>14, "PVD2_W2Ito1"=>13),
    "double_well" => Dict("EM"=>20, "LMd"=>20, "LMt"=>23, "RK4_W2Ito1"=>20, "PVD2_MT2"=>23, "PVD2_W2Ito1"=>20),
)

const PAPER = (T=5e7, num_repeats=12, sigma=1.0, bin_edges=range(-5, 5, length=31))

function main(args)
    opts = parse_cli(args)
    quick = haskey(opts, "quick")
    out = get(opts, "out", quick ? "results_quick" : "results")
    potentials = select_keys(get(opts, "potential", "all"), sort(collect(keys(POTENTIALS))))
    methods = select_keys(get(opts, "method", "all"), sort(collect(keys(METHODS))))

    for pname in potentials, mname in methods
        prob, meth = POTENTIALS[pname], METHODS[mname]
        n = NUM_STEPSIZES[pname][mname]
        stepsizes = 10 .^ (-2 .+ 0.1 .* (0:n-1))
        T, num_repeats = PAPER.T, PAPER.num_repeats
        if quick
            stepsizes = stepsizes[[1, 6, 10]]
            T, num_repeats = 1e3, 2
        end
        @info "Section 5.1: $pname / $mname" T num_repeats stepsizes Threads.nthreads()
        t = @elapsed errors = run_long_time_1D(meth.integrator, prob.V, prob.D;
            T=T, stepsizes=stepsizes, num_repeats=num_repeats, bin_edges=PAPER.bin_edges,
            sigma=PAPER.sigma, noise_integrator=meth.noise, time_transform=meth.time_transform)

        # LMt is reported against the effective stepsize h' = h⟨dt/dτ⟩
        plotted = meth.time_transform ?
            stepsizes .* time_rescaling_factor_1D(prob.V, prob.D, PAPER.sigma) : stepsizes
        dir = joinpath(out, "fig2_1D", pname)
        write_raw_csv(joinpath(dir, "raw", "$mname.csv"), plotted, errors)
        write_summary_csv(joinpath(dir, "$mname.csv"), plotted, errors)
        @info "  done in $(round(t, digits=1)) s → $dir/$mname.csv"
    end
end

main(ARGS)
