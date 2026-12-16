#=
Section 5.4 (Figure 5): stiff quartic potential with approximate Gauss–Newton diffusion (d = 6).

Usage (from the repository root):

    julia --project=. -t auto experiments/section_5_4_stiff_quartic.jl [options]

Options:
    --method     EM,PVD2_MT2,PVD2_W2Ito1 | all   (default: all)
    --stability  run the constant-diffusion stability check instead of the Figure 5 simulations
    --out        output directory                (default: results, or results_quick with --quick)
    --quick      smoke test (1000 trajectories per stepsize) — seconds, NOT paper accuracy

Problem: see src/stiff_quartic.jl. Paper settings: stepsizes h = 0.2/2^k, k = 0..5; 10^5 trajectories
at the three largest and 2·10^6 at the three smallest stepsizes, each started from an exact draw of the
invariant distribution and observed once, at T = 30 (post-processed for PVD-2).
Stability check: EM with Σ = I, 128 trajectories to T = 30 per stepsize.

Writes  <out>/fig5_stiff_quartic/V/<method>.csv           error in <V>       (exact value 3)
        <out>/fig5_stiff_quartic/omega1r1sq/<method>.csv  error in <25 r1²>  (exact value 1)
            (stepsize,mean,std = |ensemble mean - exact value| and the standard error of that mean)
        <out>/fig5_stiff_quartic/raw/<method>.csv         signed means and standard errors, all observables
        <out>/fig5_stiff_quartic/stability_constant_diffusion.csv   (with --stability)
=#
using IntegratorsForMultiplicativeNoise

const METHODS = ["EM", "PVD2_MT2", "PVD2_W2Ito1"]
# The position of a stepsize in these lists determines the seeds: do not reorder.
const PAPER = (stepsizes=[0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625], T=30.0,
               num_batches=[100, 100, 100, 2000, 2000, 2000])   # batches of 1000 trajectories
const STABILITY = (stepsizes=[0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625,
                              1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2.5e-5], T=30.0, trajectories=128)

function run_figure5(dir, methods, quick)
    names = first.(STIFF_QUARTIC_OBSERVABLES)
    exact = collect(last.(STIFF_QUARTIC_OBSERVABLES))
    num_batches = quick ? ones(Int, 6) : PAPER.num_batches
    for mname in methods
        @info "Section 5.4: $mname" T = PAPER.T trajectories = 1000 * num_batches Threads.nthreads()
        raw, errors = Vector{Float64}[], Vector{Float64}[]
        t = @elapsed for (level, h) in enumerate(PAPER.stepsizes)
            r = run_stiff_quartic(mname, level, h; T=PAPER.T, num_batches=num_batches[level])
            push!(raw, [h; r.trajectories; r.failed; vec(permutedims([r.mean r.se]))])
            # A mean over the surviving trajectories only would be biased, so do not plot it.
            if r.failed > 0
                @warn "h = $h: $(r.failed) of $(r.trajectories) trajectories blew up; stepsize omitted"
                continue
            end
            push!(errors, [h; vec(permutedims([abs.(r.mean .- exact) r.se]))])
        end
        header = "stepsize,trajectories,failed," * join(("$(n)_mean,$(n)_se" for n in names), ",")
        write_csv(joinpath(dir, "raw", "$mname.csv"), header, permutedims(reduce(hcat, raw)))
        isempty(errors) && continue
        E = permutedims(reduce(hcat, errors))
        for obs in ("V", "omega1r1sq")
            k = findfirst(==(obs), names)
            write_csv(joinpath(dir, obs, "$mname.csv"), "stepsize,mean,std", E[:, [1, 2k, 2k + 1]])
        end
        @info "  done in $(round(t, digits=1)) s → $dir/{V,omega1r1sq,raw}/$mname.csv"
    end
end

function run_stability(dir, quick)
    levels = quick ? (1:8) : eachindex(STABILITY.stepsizes)
    trajectories = quick ? 16 : STABILITY.trajectories
    rows = zeros(length(levels), 3)
    for level in levels
        h = STABILITY.stepsizes[level]
        survived = stiff_quartic_survival(level, h; T=STABILITY.T, trajectories=trajectories)
        rows[level, :] = [h, survived, trajectories]
        @info "Section 5.4, EM with Σ = I: h = $h, $survived/$trajectories trajectories reach T = $(STABILITY.T)"
    end
    write_csv(joinpath(dir, "stability_constant_diffusion.csv"), "stepsize,survived,trajectories", rows)
end

function main(args)
    opts = parse_cli(args)
    quick = haskey(opts, "quick")
    out = get(opts, "out", quick ? "results_quick" : "results")
    dir = joinpath(out, "fig5_stiff_quartic")
    if haskey(opts, "stability")
        run_stability(dir, quick)
    else
        run_figure5(dir, select_keys(get(opts, "method", "all"), METHODS), quick)
    end
end

main(ARGS)
