#=
Problem definitions used in Section 5 of
"Langevin sampling with position-dependent diffusion" that are not already in
potentials.jl / diffusion_tensors.jl.

Convention: the SDE is  dX = [-D D^T ∇V + (σ²/2) div(D D^T)] dt + σ D dW,
where `D` is the diffusion factor (called Σ in the paper). Its invariant density
is ∝ exp(-2 V / σ²).
=#

# ---------------------------------------------------------------------------
# Section 5.1, double-well potential: Σ(x) = exp(V(x)/4), V = softWell1D
# ---------------------------------------------------------------------------
function DexpSoftWell1D(q::T) where T<:Real
    return exp(softWell1D(q) / 4)
end

# ---------------------------------------------------------------------------
# Section 5.3, ring potential in d dimensions:
#   V(x) = (k/2) (1 - |x|)^2 with k = 50,   Σ(x) = I - x x^T / (2 |x|^2)
# Ported from the original cluster drivers (MT2_10D.jl, EM_10D.jl, ...).
# ---------------------------------------------------------------------------
function ring_V(q::AbstractVector{T}) where T<:Real
    q_norm = sqrt(sum(q_i^2 for q_i in q))
    return 25 * ((1 - q_norm)^2)
end

function ring_gradV(q::AbstractVector{T}) where T<:Real
    q_norm = sqrt(sum(q_i^2 for q_i in q))
    if q_norm == 0
        return zero(q)
    end
    return -50 * (1 - q_norm) * (q / q_norm)
end

"Diffusion factor Σ(x) = I - x x^T / (2|x|^2) (a d×d matrix)."
function ring_D(q::AbstractVector{T}) where T<:Real
    n = length(q)
    identity = Matrix{T}(I, n, n)
    q_norm_sq = sum(q_i^2 for q_i in q)
    return identity - q * q' / (2 * q_norm_sq)
end

"j-th column of Σ(x), without assembling the matrix."
function ring_D_column(q::AbstractVector{T}, j::Int) where T<:Real
    q_norm_sq = sum(q_i^2 for q_i in q)
    column_j = -(q .* q[j]) ./ (2 * q_norm_sq)
    column_j[j] += 1
    return column_j
end

"div(Σ Σ^T)(x) = -(3/4)(d-1) x / |x|^2."
function ring_div_DDT(q::AbstractVector{T}) where T<:Real
    d = length(q)
    q_norm_sq = sum(q_i^2 for q_i in q)
    if q_norm_sq == 0
        return zero(q)
    end
    return -(3 / 4) * (d - 1) * q / q_norm_sq
end

square_norm(x::AbstractVector) = sum(abs2, x)

"Exact ⟨|x|^2⟩ under ρ ∝ exp(-2V/σ²) for the ring potential (σ = 1), by radial quadrature."
function ring_expected_square_norm(dim::Int; sigma=1.0)
    V_radial(r) = 25 * (1 - r)^2
    w(r) = exp(-2 * V_radial(r) / sigma^2)
    num = quadgk(r -> r^(dim + 1) * w(r), 0, Inf; rtol=1e-12)[1]
    den = quadgk(r -> r^(dim - 1) * w(r), 0, Inf; rtol=1e-12)[1]
    return num / den
end
