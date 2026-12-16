#=
Experiment drivers for Section 5 of the paper.

  * run_long_time_1D        – Section 5.1 (Figure 2): histogram error of long trajectory averages.
  * run_finite_time_2D_job  – Section 5.2 (Figure 3): finite-time ensemble average of |x|^2.
  * run_long_time_ND        – Section 5.3 (Figure 4): trajectory average of |x|^2, ring potential.

Each returns raw data; `write_summary_csv` turns a (stepsizes × repeats) error
matrix into the `stepsize,mean,std,max,min` files read by plotting/make_figures.py.
=#

# ---------------------------------------------------------------------------
# Section 5.1 — one dimension
# ---------------------------------------------------------------------------
"""
    run_long_time_1D(integrator, V, D; T, stepsizes, num_repeats, bin_edges,
                     sigma=1.0, noise_integrator=nothing, n=nothing,
                     time_transform=false, chunk_size=100_000)

For each repeat r (seeded with r, started from x0 ~ N(0,1)) and each stepsize
(largest first, each continuing from where the previous one finished), run a
trajectory of length `T` and return the histogram error (31) of the trajectory
against the exact invariant measure. Returns a (length(stepsizes) × num_repeats)
matrix; entries are `NaN` where the trajectory became non-finite (unstable).

With `time_transform=true` the integrator is applied to the time-rescaled
problem (potential V - (σ²/2) log D, unit diffusion) and samples are reweighted
by g = 1/D (the LMt scheme of the paper).
"""
function run_long_time_1D(integrator, V, D; T, stepsizes, num_repeats, bin_edges,
                          sigma=1.0, noise_integrator=nothing, n=nothing,
                          time_transform=false, chunk_size=100_000)
    probabilities = exact_bin_probabilities_1D(V, sigma, bin_edges)
    nbins = length(bin_edges) - 1

    if time_transform
        V_int = x -> V(x) - sigma^2 * log(D(x)) / 2
        D_int = Dconst1D
        weight = x -> 1 / D(x)
    else
        V_int = V
        D_int = D
        weight = x -> 1.0
    end
    Vprime = differentiate1D(V_int)
    D2prime = differentiate1D(x -> D_int(x)^2)

    errors = fill(NaN, length(stepsizes), num_repeats)

    Threads.@threads for repeat in 1:num_repeats
        Random.seed!(repeat)
        x = randn()
        for idx in reverse(eachindex(stepsizes))
            dt = stepsizes[idx]
            total_samples = floor(Int, T / dt)
            remaining = total_samples
            counts = zeros(nbins)
            weight_sum = 0.0
            R = nothing
            stable = true
            while remaining > 0
                m = min(remaining, chunk_size)
                traj, R_new = integrator(x, Vprime, D_int, D2prime, sigma, m, dt, R, noise_integrator, n)
                if !all(isfinite, traj)
                    stable = false
                    break
                end
                for q in traj
                    g = weight(q)
                    weight_sum += g
                    b = bin_index(bin_edges, q)
                    b > 0 && (counts[b] += g)
                end
                x = traj[end]
                R = R_new
                remaining -= m
            end
            if stable
                normaliser = time_transform ? weight_sum : total_samples
                errors[idx, repeat] = histogram_L1_error(counts, normaliser, probabilities)
            else
                x = randn()   # restart the chain for the next (smaller) stepsize
            end
        end
    end
    return errors
end

# ---------------------------------------------------------------------------
# Section 5.2 — two dimensions, finite-time ensemble averages
# ---------------------------------------------------------------------------
"""
    run_finite_time_2D_job(job_id, integrator, V, D; phi, exact_value, stepsizes,
                           T=30, burn_in_T=30, trajectories_per_job=100_000,
                           trajectories_per_burn_in=100, bounds=12.0,
                           sigma=1.0, noise_integrator=nothing, postprocessed=false)

Port of the Baobab job script used for Figure 3. For every stepsize, the job runs
`trajectories_per_job / trajectories_per_burn_in` burn-ins (x0 ~ N(0, I), run to
`burn_in_T`), and from each burnt-in point `trajectories_per_burn_in` independent
trajectories to time `T`, recording φ(X_T) - E_ρ[φ]. For PVD-2
(`postprocessed=true`) the post-processed value at time T is used. Trajectories
that leave the box [-bounds, bounds]² or become non-finite are discarded.

Returns a matrix with rows `[stepsize, Σ(φ(X_T) - E_ρ φ), number of accepted trajectories]`.
"""
function run_finite_time_2D_job(job_id::Integer, integrator, V, D; phi, exact_value, stepsizes,
                                T=30, burn_in_T=30, trajectories_per_job=100_000,
                                trajectories_per_burn_in=100, bounds=12.0,
                                sigma=1.0, noise_integrator=nothing, postprocessed=false)
    Vprime = differentiate2D(V)
    DDT = (x, y) -> D(x, y) * transpose(D(x, y))
    div_DDT = symbolic_matrix_divergence2D(DDT)

    num_burn_ins = trajectories_per_job ÷ trajectories_per_burn_in
    seed_base = job_id * (trajectories_per_job + num_burn_ins)
    in_box(traj) = all(isfinite, traj) && all(abs.(traj) .<= bounds)
    # PVD-2 stores the post-processed value computed from X_{i-1} in column i, so
    # one extra step gives the post-processed value at time T = m h.
    extra = postprocessed ? 1 : 0

    result = zeros(length(stepsizes), 3)
    for (k, dt) in enumerate(stepsizes)
        m_burn = floor(Int, burn_in_T / dt)
        m = floor(Int, T / dt)
        sums = zeros(num_burn_ins)
        accepted = zeros(Int, num_burn_ins)
        Threads.@threads for b in 1:num_burn_ins
            Random.seed!(seed_base + (b - 1) * trajectories_per_burn_in)
            x0 = randn(2)
            burn, _ = integrator(x0, Vprime, D, div_DDT, sigma, m_burn + extra, dt, nothing, noise_integrator, nothing)
            in_box(burn) || continue
            x_start = burn[:, end]
            for t in 1:trajectories_per_burn_in
                Random.seed!(seed_base + (b - 1) * trajectories_per_burn_in + t - 1)
                traj, _ = integrator(x_start, Vprime, D, div_DDT, sigma, m + extra, dt, nothing, noise_integrator, nothing)
                in_box(traj) || continue
                sums[b] += phi(traj[:, end]) - exact_value
                accepted[b] += 1
            end
        end
        result[k, :] = [dt, sum(sums), sum(accepted)]
    end
    return result
end

"""
    summarise_finite_time_2D(job_results)

Combine per-job results (each as returned by `run_finite_time_2D_job`) into rows
`[stepsize, |pooled mean error|, standard error across jobs]`.
"""
function summarise_finite_time_2D(job_results::Vector{<:AbstractMatrix})
    stepsizes = job_results[1][:, 1]
    sums = reduce(hcat, [r[:, 2] for r in job_results])
    counts = reduce(hcat, [r[:, 3] for r in job_results])
    pooled = vec(sum(sums, dims=2) ./ sum(counts, dims=2))
    njobs = length(job_results)
    job_means = sums ./ counts
    sem = njobs > 1 ? vec(std(job_means, dims=2)) ./ sqrt(njobs) : fill(NaN, length(stepsizes))
    keep = isfinite.(pooled)
    return hcat(stepsizes[keep], abs.(pooled[keep]), sem[keep])
end

# ---------------------------------------------------------------------------
# Section 5.3 — ring potential in d dimensions
# ---------------------------------------------------------------------------
"""
    run_long_time_ND(integrator, dim; T, stepsizes, num_repeats, sigma=1.0,
                     noise_integrator=nothing, chunk_size=max(1, 10^6 ÷ dim))

For each repeat r (seeded with r) and each stepsize (largest first, each started
afresh from x0 ~ N(0, I_d)), run a trajectory of length `T` for the ring
potential and return |(1/N) Σ |x_n|^2 - E_ρ|x|^2|. Returns a
(length(stepsizes) × num_repeats) matrix, `NaN` where the trajectory blew up.
"""
function run_long_time_ND(integrator, dim::Integer; T, stepsizes, num_repeats, sigma=1.0,
                          noise_integrator=nothing, chunk_size=max(1, 10^6 ÷ dim))
    exact = ring_expected_square_norm(dim; sigma=sigma)
    errors = fill(NaN, length(stepsizes), num_repeats)

    Threads.@threads for repeat in 1:num_repeats
        Random.seed!(repeat)
        for idx in reverse(eachindex(stepsizes))
            dt = stepsizes[idx]
            x = randn(dim)
            total_samples = floor(Int, T / dt)
            remaining = total_samples
            obs_sum = 0.0
            stable = true
            while remaining > 0
                m = min(remaining, chunk_size)
                traj = integrator(x, ring_gradV, ring_D, ring_div_DDT, ring_D_column, nothing, nothing,
                                  sigma, m, dt, noise_integrator)
                if !all(isfinite, traj)
                    stable = false
                    break
                end
                obs_sum += sum(square_norm, eachcol(traj))
                x = traj[:, end]
                remaining -= m
            end
            stable && (errors[idx, repeat] = abs(obs_sum / total_samples - exact))
        end
    end
    return errors
end

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
function write_csv(path, header::AbstractString, rows::AbstractMatrix)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, header)
        for i in axes(rows, 1)
            println(io, join((repr(Float64(v)) for v in rows[i, :]), ","))
        end
    end
    return path
end

"""
    write_summary_csv(path, stepsizes, errors)

Write `stepsize,mean,std,max,min` over repeats (columns of `errors`), skipping
stepsizes at which any repeat was unstable. (std is the population std, as in
the cached paper data.)
"""
function write_summary_csv(path, stepsizes, errors::AbstractMatrix)
    rows = Vector{Vector{Float64}}()
    for i in eachindex(stepsizes)
        e = errors[i, :]
        all(isfinite, e) || continue
        push!(rows, [stepsizes[i], mean(e), std(e; corrected=false), maximum(e), minimum(e)])
    end
    isempty(rows) && @warn "No stable stepsizes; nothing written to $path"
    isempty(rows) && return nothing
    return write_csv(path, "stepsize,mean,std,max,min", permutedims(reduce(hcat, rows)))
end

"Write the raw (stepsizes × repeats) matrix, first column = stepsize."
function write_raw_csv(path, stepsizes, errors::AbstractMatrix)
    header = "stepsize," * join(("repeat_$r" for r in axes(errors, 2)), ",")
    return write_csv(path, header, hcat(collect(stepsizes), errors))
end

function read_csv(path)
    lines = readlines(path)
    return permutedims(reduce(hcat, [parse.(Float64, split(l, ",")) for l in lines[2:end]]))
end

# ---------------------------------------------------------------------------
# Minimal command-line parsing: `--key value` pairs and bare `--flag`s.
# ---------------------------------------------------------------------------
function parse_cli(args)
    opts = Dict{String,String}()
    i = 1
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || error("Unexpected argument '$a' (options look like --key value)")
        key = a[3:end]
        if i < length(args) && !startswith(args[i+1], "--")
            opts[key] = args[i+1]
            i += 2
        else
            opts[key] = "true"
            i += 1
        end
    end
    return opts
end

"Select names from a comma-separated CLI value; \"all\" selects every key."
function select_keys(value, available)
    value == "all" && return collect(available)
    chosen = String.(split(value, ","))
    for c in chosen
        c in available || error("Unknown choice '$c'; available: $(join(available, ", ")), all")
    end
    return chosen
end

"Parse a job list such as \"3\", \"1-120\" or \"1,5,7\"."
function parse_job_ids(s)
    ids = Int[]
    for part in split(s, ",")
        if occursin("-", part)
            a, b = parse.(Int, split(part, "-"))
            append!(ids, a:b)
        else
            push!(ids, parse(Int, part))
        end
    end
    return ids
end
