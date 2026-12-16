#=
Section 5.3 (Figure 4): ring potential in d = 10 and d = 100, error in the trajectory average of |x|².

Usage (from the repository root):

    julia --project=. -t auto experiments/section_5_3_ring_potential.jl [options]

Options:
    --dim     10,100 | all                       (default: all)
    --method  EM,LMd,RK4_MT2,PVD2_MT2 | all      (default: all)
    --out     output directory                   (default: results, or results_quick with --quick)
    --quick   tiny smoke test (T = 20 / 2, 2 repeats, 3 stepsizes) — seconds, NOT paper accuracy

Paper settings: V(x) = 25 (1 - |x|)², Σ(x) = I - xxᵀ/(2|x|²), σ = 1, 12 repeats,
T = 1e6 (d = 10) and T = 1e4 (d = 100), noise integrator MT2.
Stepsizes: 10 .^ range(-1.8, -0.8, length=10), the grid of the original cluster drivers.

Writes  <out>/fig4_ring/d<dim>/<method>.csv      (stepsize,mean,std,max,min)
        <out>/fig4_ring/d<dim>/raw/<method>.csv  (stepsize × repeat errors)
=#
using IntegratorsForMultiplicativeNoise, LinearAlgebra
BLAS.set_num_threads(1)   # parallelism is over repeats (Julia threads)

const METHODS = Dict(
    "EM"       => (integrator=euler_maruyamaND,             noise=nothing),
    "LMd"      => (integrator=lmd_ND, noise=nothing),
    "RK4_MT2"  => (integrator=rk4_ND,           noise=MT2_ND),
    "PVD2_MT2" => (integrator=pvd2_ND,               noise=MT2_ND),
)

const PAPER = (stepsizes=10 .^ range(-1.8, -0.8, length=10), T=Dict(10 => 1e6, 100 => 1e4),
               num_repeats=12, sigma=1.0)

function main(args)
    opts = parse_cli(args)
    quick = haskey(opts, "quick")
    out = get(opts, "out", quick ? "results_quick" : "results")
    dims = parse.(Int, select_keys(get(opts, "dim", "all"), ["10", "100"]))
    methods = select_keys(get(opts, "method", "all"), sort(collect(keys(METHODS))))

    for dim in dims, mname in methods
        meth = METHODS[mname]
        stepsizes, T, num_repeats = PAPER.stepsizes, PAPER.T[dim], PAPER.num_repeats
        if quick
            stepsizes = stepsizes[[1, 5, 10]]
            T, num_repeats = (dim == 10 ? 20.0 : 2.0), 2
        end
        @info "Section 5.3: d = $dim / $mname" T num_repeats Threads.nthreads()
        t = @elapsed errors = run_long_time_ND(meth.integrator, dim; T=T, stepsizes=stepsizes,
            num_repeats=num_repeats, sigma=PAPER.sigma, noise_integrator=meth.noise)
        dir = joinpath(out, "fig4_ring", "d$dim")
        write_raw_csv(joinpath(dir, "raw", "$mname.csv"), stepsizes, errors)
        write_summary_csv(joinpath(dir, "$mname.csv"), stepsizes, errors)
        @info "  done in $(round(t, digits=1)) s → $dir/$mname.csv"
    end
end

main(ARGS)
