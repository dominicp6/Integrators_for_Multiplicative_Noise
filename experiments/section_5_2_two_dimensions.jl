#=
Section 5.2 (Figure 3): quadruple-well potential in 2D, finite-time ensemble error in E|x|².

Usage (from the repository root):

    # run independent jobs (e.g. one per SLURM array task)
    julia --project=. -t auto experiments/section_5_2_two_dimensions.jl --jobs 1-12 [options]
    # combine the job files into the summary CSVs read by the plotting script
    julia --project=. experiments/section_5_2_two_dimensions.jl --summarise [options]

Options:
    --diffusion  isotropic,anisotropic | all     (Σ1 = Moro–Cardin, Σ2 = I - xxᵀ/(2|x|²+1); default all)
    --method     EM,LMd,RK4_W2Ito1,PVD2_MT2,PVD2_W2Ito1 | all   (default all)
    --jobs       job ids, e.g. 7, 1-12 or 1,4,9 (each job = 1e5 trajectories per stepsize)
    --summarise  aggregate existing job files instead of running
    --out        output directory (default: results, or results_quick with --quick)
    --quick      tiny smoke test (T = 10, 100 trajectories per job, 3 stepsizes) — seconds

Paper settings (ported from the Baobab job script that produced the data):
stepsizes 10 .^ range(-2, -0.1, length=20), T = 30, each job draws 1000 starting
points x0 ~ N(0, I), runs each to time 30 (burn-in), then runs 100 independent
trajectories of length T = 30 from each burnt-in point; trajectories leaving
[-12, 12]² are discarded. Plotted error: |pooled mean of |X_T|² - E_ρ|x|²|; the
band is the standard error across jobs. The paper uses 12 jobs (1.2e6 trajectories
per stepsize), consistent with the width of the cached error bands.

Writes  <out>/fig3_2D/<diffusion>/raw/<method>/job_<id>.csv   (stepsize, Σ error, accepted)
        <out>/fig3_2D/<diffusion>/<method>.csv                (stepsize,mean,std)
=#
using IntegratorsForMultiplicativeNoise

const DIFFUSIONS = Dict("isotropic" => DmoroCardin, "anisotropic" => Danisotropic)

const METHODS = Dict(
    "EM"          => (integrator=euler_maruyama2D,             noise=nothing,   postprocessed=false),
    "LMd"         => (integrator=lmd_2D, noise=nothing,   postprocessed=false),
    "RK4_W2Ito1"  => (integrator=rk4_2D,           noise=W2Ito1_2D, postprocessed=false),
    "PVD2_MT2"    => (integrator=pvd2_2D,               noise=MT2_2D,    postprocessed=true),
    "PVD2_W2Ito1" => (integrator=pvd2_2D,               noise=W2Ito1_2D, postprocessed=true),
)

const PAPER = (stepsizes=10 .^ range(-2, -0.1, length=20), T=30.0, burn_in_T=30.0,
               trajectories_per_job=100_000, trajectories_per_burn_in=100, sigma=1.0, bounds=12.0)
const QUICK = (stepsizes=[0.1, 0.25, 0.5], T=10.0, burn_in_T=10.0,
               trajectories_per_job=100, trajectories_per_burn_in=100, sigma=1.0, bounds=12.0)

function main(args)
    opts = parse_cli(args)
    quick = haskey(opts, "quick")
    cfg = quick ? QUICK : PAPER
    out = get(opts, "out", quick ? "results_quick" : "results")
    diffusions = select_keys(get(opts, "diffusion", "all"), sort(collect(keys(DIFFUSIONS))))
    methods = select_keys(get(opts, "method", "all"), sort(collect(keys(METHODS))))

    if haskey(opts, "summarise")
        for dname in diffusions, mname in methods
            dir = joinpath(out, "fig3_2D", dname)
            jobdir = joinpath(dir, "raw", mname)
            isdir(jobdir) || (@warn "No job files in $jobdir"; continue)
            files = filter(f -> startswith(f, "job_"), readdir(jobdir))
            isempty(files) && continue
            summary = summarise_finite_time_2D([read_csv(joinpath(jobdir, f)) for f in files])
            write_csv(joinpath(dir, "$mname.csv"), "stepsize,mean,std", summary)
            @info "Summarised $(length(files)) jobs → $dir/$mname.csv"
        end
        return
    end

    haskey(opts, "jobs") || error("Pass --jobs (e.g. --jobs 1-12) or --summarise")
    job_ids = parse_job_ids(opts["jobs"])
    exact = exact_expectation_2D(softQuadrupleWell2D, cfg.sigma, square_norm)
    @info "Section 5.2: E_ρ|x|² = $exact" Threads.nthreads()

    for dname in diffusions, mname in methods, job in job_ids
        meth = METHODS[mname]
        t = @elapsed res = run_finite_time_2D_job(job, meth.integrator, softQuadrupleWell2D, DIFFUSIONS[dname];
            phi=square_norm, exact_value=exact, stepsizes=cfg.stepsizes, T=cfg.T, burn_in_T=cfg.burn_in_T,
            trajectories_per_job=cfg.trajectories_per_job, trajectories_per_burn_in=cfg.trajectories_per_burn_in,
            bounds=cfg.bounds, sigma=cfg.sigma, noise_integrator=meth.noise, postprocessed=meth.postprocessed)
        path = joinpath(out, "fig3_2D", dname, "raw", mname, "job_$job.csv")
        write_csv(path, "stepsize,sum_error,accepted", res)
        @info "  $dname / $mname / job $job done in $(round(t, digits=1)) s → $path"
    end
end

main(ARGS)
