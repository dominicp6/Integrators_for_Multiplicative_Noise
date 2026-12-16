#=
Exact quantities of the invariant measure ρ(x) ∝ exp(-2 V(x) / σ²), used as
references for the errors reported in Section 5.
=#

"""
    exact_bin_probabilities_1D(V, sigma, bin_edges; domain=(-12, 12))

Exact occupancy probabilities ω_i of the bins `[bin_edges[i], bin_edges[i+1])`.
"""
function exact_bin_probabilities_1D(V, sigma, bin_edges; domain=(-12, 12))
    f(q) = exp(-2 * V(q) / sigma^2)
    Z = quadgk(f, domain[1], domain[2]; rtol=1e-12)[1]
    return [quadgk(f, bin_edges[i], bin_edges[i+1]; rtol=1e-12)[1] / Z for i in 1:length(bin_edges)-1]
end

"""
    histogram_L1_error(counts, total_samples, probabilities)

E_hist = (1/M) Σ_i |ω_i - ω̂_i|, equation (31) of the paper.
"""
function histogram_L1_error(counts, total_samples, probabilities)
    return sum(abs.(counts ./ total_samples .- probabilities)) / length(probabilities)
end

"Index of the bin containing x (bins are [e_i, e_{i+1})), or 0 if x is outside the bins."
function bin_index(bin_edges, x)
    (isfinite(x) && bin_edges[1] <= x < bin_edges[end]) || return 0
    return searchsortedlast(bin_edges, x)
end

"""
    exact_expectation_2D(V, sigma, phi; box=(-5.0, 5.0))

E_ρ[φ] for a 2D potential `V(x, y)`, by nested Gauss–Kronrod quadrature on a box.
"""
function exact_expectation_2D(V, sigma, phi; box=(-5.0, 5.0))
    a, b = box
    w(x, y) = exp(-2 * V(x, y) / sigma^2)
    inner(g) = x -> quadgk(y -> g(x, y), a, b; rtol=1e-10)[1]
    Z = quadgk(inner(w), a, b; rtol=1e-10)[1]
    num = quadgk(inner((x, y) -> phi([x, y]) * w(x, y)), a, b; rtol=1e-10)[1]
    return num / Z
end

"""
    time_rescaling_factor_1D(V, D, sigma; domain=(-20, 20))

⟨dt/dτ⟩ = 1 / ∫ ρ(x) D(x) dx for the time-rescaled (LMt) scheme, whose time
transformation is dt = dτ / D(x). Used to convert LMt stepsizes into effective
stepsizes h' = h ⟨dt/dτ⟩ (Section 5).
"""
function time_rescaling_factor_1D(V, D, sigma; domain=(-20, 20))
    rho(x) = exp(-2 * V(x) / sigma^2)
    Z = quadgk(rho, domain[1], domain[2]; rtol=1e-12)[1]
    return 1 / (quadgk(x -> rho(x) * D(x), domain[1], domain[2]; rtol=1e-12)[1] / Z)
end
