#=
Section 5.4 (Figure 5): stiff quartic potential with approximate Gauss–Newton diffusion.

State z = (x1, y1, x2, y2, x3, y3), residuals r_j = y_j - a_j x_j², and

    V(z) = ½ Σ_j (x_j² + ω_j² r_j²) + ε (x1 x2 + x2 x3),   ω = (5, 15, 45), a = (0.6, 0.8, 1), ε = ½.

The diffusion is block diagonal. With c_j = 2 a_j x_j, the block D_j = Σ_j² = [1 c_j; c_j c_j² + ω_j⁻²]
is the inverse Gauss–Newton matrix of the *uncoupled* (ε = 0) potential, and Σ_j is its principal
symmetric square root. In the convention of this code base σ = √2, so that ρ ∝ exp(-V).

A run needs ~2·10¹⁰ steps, so the integrators are written out here as allocation-free kernels on
6-tuples that exploit the 2×2 blocks, instead of calling `euler_maruyamaND` / `pvd2_ND`.
The schemes are the same. B = σΣ denotes the complete noise coefficient: σ enters there and nowhere else.

The order of the random draws and the seeds (`stiff_quartic_seed`) are those of the runs in the paper;
changing either means data/paper/fig5_stiff_quartic can no longer be reproduced path by path.
=#

const SQ_A = (0.6, 0.8, 1.0)
const SQ_OMEGA = (5.0, 15.0, 45.0)
const SQ_EPS = 0.5

# ---------------------------------------------------------------------------
# Problem
# ---------------------------------------------------------------------------
"(Qx)_j = x_j + ε (sum of the neighbouring x's); i is the index of x_j in z."
@inline sq_Qx(z, i) = z[i] + SQ_EPS * ((i > 1 ? z[i-2] : 0.0) + (i < 5 ? z[i+2] : 0.0))

"Drift F = -ΣΣᵀ∇V + div(ΣΣᵀ), simplified analytically (the stiff factors ω² cancel)."
@inline function stiff_quartic_drift(z)
    ntuple(Val(6)) do k
        j = (k + 1) ÷ 2
        i = 2j - 1
        x, q = z[i], sq_Qx(z, i)
        isodd(k) ? -q : -2SQ_A[j] * x * q - (z[i+1] - SQ_A[j] * x^2) + 2SQ_A[j]
    end
end

"∇V, used only by the constant-diffusion comparison."
@inline function stiff_quartic_gradV(z)
    ntuple(Val(6)) do k
        j = (k + 1) ÷ 2
        i = 2j - 1
        w2r = SQ_OMEGA[j]^2 * (z[i+1] - SQ_A[j] * z[i]^2)
        isodd(k) ? sq_Qx(z, i) - 2SQ_A[j] * z[i] * w2r : w2r
    end
end

"Entries (B11, B12, B22) of the symmetric block B_j = √2 Σ_j, which depends on x_j only."
@inline function sq_B(x, j)
    c = 2SQ_A[j] * x
    w = 1 / SQ_OMEGA[j]
    s = sqrt(2.0) / sqrt(1 + c^2 + w^2 + 2w)
    (s * (1 + w), s * c, s * (c^2 + w^2 + w))
end

"B(z) R"
@inline function sq_B_times(z, R)
    ntuple(Val(6)) do k
        i = isodd(k) ? k : k - 1
        b = sq_B(z[i], (i + 1) ÷ 2)
        isodd(k) ? b[1] * R[i] + b[2] * R[i+1] : b[2] * R[i] + b[3] * R[i+1]
    end
end

# Invariant distribution: x ~ N(0, Q⁻¹) with Q = tridiag(ε, 1, ε), and independently r_j ~ N(0, ω_j⁻²).
const SQ_X_ROOT = Matrix(cholesky(Symmetric(inv([1 SQ_EPS 0; SQ_EPS 1 SQ_EPS; 0 SQ_EPS 1]))).L)

"Exact draw from ρ ∝ exp(-V)."
function stiff_quartic_exact_sample(rng)
    x = SQ_X_ROOT * randn(rng, 3)
    r = randn(rng, 3) ./ SQ_OMEGA
    ntuple(k -> (j = (k + 1) ÷ 2; isodd(k) ? x[j] : SQ_A[j] * x[j]^2 + r[j]), Val(6))
end

"Names and exact means of the recorded observables. Figure 5 shows `V` (B) and `omega1r1sq` (C)."
const STIFF_QUARTIC_OBSERVABLES = (
    "x1^2" => 1.5, "x2^2" => 2.0, "x3^2" => 1.5, "x1^4" => 6.75, "x2^4" => 12.0, "x3^4" => 6.75,
    "omega1r1sq" => 1.0, "omega2r2sq" => 1.0, "omega3r3sq" => 1.0, "x1x2" => -1.0, "x2x3" => -1.0, "V" => 3.0)

@inline function sq_observables(z)
    x1, x2, x3 = z[1], z[3], z[5]
    r1 = SQ_OMEGA[1]^2 * (z[2] - SQ_A[1] * x1^2)^2
    r2 = SQ_OMEGA[2]^2 * (z[4] - SQ_A[2] * x2^2)^2
    r3 = SQ_OMEGA[3]^2 * (z[6] - SQ_A[3] * x3^2)^2
    V = (x1^2 + x2^2 + x3^2 + r1 + r2 + r3) / 2 + SQ_EPS * (x1 * x2 + x2 * x3)
    (x1^2, x2^2, x3^2, x1^4, x2^4, x3^4, r1, r2, r3, x1 * x2, x2 * x3, V)
end

# ---------------------------------------------------------------------------
# Noise integrators: displacement of block j, for Gaussians R and random signs χ.
# Only the x-component of a stage matters, since B_j depends on x_j alone.
# ---------------------------------------------------------------------------
@inline function sq_noise(::Val{:MT2}, x, h, j, R, χ)
    i = 2j - 1
    u, v, s, t = R[i], R[i+1], χ[i], χ[i+1]
    b = sq_B(x, j)
    # column 1
    δ = h * (b[1] * (u^2 - 1) + b[2] * (u * v + t)) / 2
    bp, bm = sq_B(x + δ, j), sq_B(x - δ, j)
    dx = (bp[1] - bm[1]) / 2
    dy = (bp[2] - bm[2]) / 2
    # column 2
    δ = h * (b[1] * (u * v - t) + b[2] * (v^2 - 1)) / 2
    bp, bm = sq_B(x + δ, j), sq_B(x - δ, j)
    dx += (bp[2] - bm[2]) / 2
    dy += (bp[3] - bm[3]) / 2
    # symmetric random stages
    δ = sqrt(h / 2) * (b[1] * s + b[2] * t)
    bp, bm = sq_B(x + δ, j), sq_B(x - δ, j)
    (dx + sqrt(h) / 2 * ((bp[1] + bm[1]) * u + (bp[2] + bm[2]) * v),
     dy + sqrt(h) / 2 * ((bp[2] + bm[2]) * u + (bp[3] + bm[3]) * v))
end

@inline function sq_noise(::Val{:W2Ito1}, x, h, j, R, χ)
    i = 2j - 1
    u, v = R[i], R[i+1]
    χ1, χ2 = χ[1], χ[2]          # two signs, shared by all blocks
    b = sq_B(x, j)
    sh = sqrt(h)
    # column 1
    bp = sq_B(x + sh / 2 * b[1] * χ1 + sh * b[2] * v * (1 - χ2) / 2, j)
    bm = sq_B(x - sh / 2 * b[1] * χ1, j)
    J = χ1 * (u^2 - 1) / 2
    dx = sh * (-b[1] + bp[1] + bm[1]) * u + 2sh * (b[1] - bm[1]) * J
    dy = sh * (-b[2] + bp[2] + bm[2]) * u + 2sh * (b[2] - bm[2]) * J
    # column 2
    bp = sq_B(x + sh / 2 * b[2] * χ1 + sh * b[1] * u * (1 + χ2) / 2, j)
    bm = sq_B(x - sh / 2 * b[2] * χ1, j)
    J = χ1 * (v^2 - 1) / 2
    (dx + sh * (-b[2] + bp[2] + bm[2]) * v + 2sh * (b[2] - bm[2]) * J,
     dy + sh * (-b[3] + bp[3] + bm[3]) * v + 2sh * (b[3] - bm[3]) * J)
end

@inline function sq_noise(kind, z, h, R, χ)
    n1, n2, n3 = sq_noise(kind, z[1], h, 1, R, χ), sq_noise(kind, z[3], h, 2, R, χ), sq_noise(kind, z[5], h, 3, R, χ)
    (n1..., n2..., n3...)
end

# ---------------------------------------------------------------------------
# One step: (z, F_prev) -> (z_new, F_new), with F_prev = F(previous post-processed state) for PVD-2
# ---------------------------------------------------------------------------
@inline sq_step(::Val{:EM}, z, F_prev, h, R, χ) =
    (z .+ h .* stiff_quartic_drift(z) .+ sqrt(h) .* sq_B_times(z, R), F_prev)

@inline function sq_step_pvd2(noise, z, F_prev, h, R, χ)
    F = stiff_quartic_drift(sq_postprocess(z, h, R))
    (z .+ h .* F .+ sq_noise(noise, z .+ (h / 4) .* F_prev, h, R, χ), F)
end
@inline sq_step(::Val{:PVD2_MT2}, args...) = sq_step_pvd2(Val(:MT2), args...)
@inline sq_step(::Val{:PVD2_W2Ito1}, args...) = sq_step_pvd2(Val(:W2Ito1), args...)

"Post-processor of PVD-2: z + ½√h B(z) R."
@inline sq_postprocess(z, h, R) = z .+ (sqrt(h) / 2) .* sq_B_times(z, R)

# ---------------------------------------------------------------------------
# Figure 5 (B, C): independent trajectories observed once, at time T
# ---------------------------------------------------------------------------
const STIFF_QUARTIC_BATCH = 1000   # trajectories per batch (unit of work and of the seed schedule)
const SQ_METHOD_ID = Dict("EM" => 1, "PVD2_MT2" => 2, "PVD2_W2Ito1" => 3)

"""
Seed offset of a batch; trajectory r = 1..1000 of the batch uses `Xoshiro(offset + r)`. `level` is the
index of h in (0.2, 0.1, ..., 0.00625). The paper's data come from two runs (batches 1-100 and 101-2000),
hence the two ranges; no seed is used twice.
"""
function stiff_quartic_seed(method, level, batch)
    id = SQ_METHOD_ID[method]
    batch <= 100 ? 11_261_110 + 10_000_000id + 1_000_000level + STIFF_QUARTIC_BATCH * (batch - 1) :
                   1_000_000_000 + 100_000_000id + 10_000_000level + STIFF_QUARTIC_BATCH * (batch - 101)
end

function sq_endpoint(method::Val{M}, h, nsteps, seed) where {M}
    rng = Xoshiro(seed)
    z = stiff_quartic_exact_sample(rng)
    F_prev = stiff_quartic_drift(z)
    for _ in 1:nsteps
        R = ntuple(_ -> randn(rng), Val(6))
        χ = ntuple(_ -> rand(rng, Bool) ? 1.0 : -1.0, Val(6))   # always six, also if fewer are needed
        z, F_prev = sq_step(method, z, F_prev, h, R, χ)
        all(isfinite, z) || break
    end
    M == :EM || (z = sq_postprocess(z, h, ntuple(_ -> randn(rng), Val(6))))
    return sq_observables(z)
end

"Sums and sums of squares of the observables over one batch, and the number of non-finite trajectories."
function stiff_quartic_batch(method::Val, h, T, seed)
    nsteps = round(Int, T / h)
    nsteps > 0 && nsteps * h ≈ T || error("T must be a positive multiple of h")
    s = s2 = ntuple(_ -> 0.0, Val(12))
    failed = 0
    for r in 1:STIFF_QUARTIC_BATCH
        φ = sq_endpoint(method, h, nsteps, seed + r)
        if all(isfinite, φ)
            s = s .+ φ
            s2 = s2 .+ φ .^ 2
        else
            failed += 1
        end
    end
    return (s, s2, failed)
end

"""
    run_stiff_quartic(method, level, h; T=30.0, num_batches)

Run `1000 num_batches` independent trajectories from exact draws of ρ to time `T`, evaluate all
observables once per trajectory, at time `T` (post-processed for PVD-2), and return
`(mean, se, trajectories, failed)`: ensemble means, their standard errors, and the number of trajectories
in total and that became non-finite. The result does not depend on the number of threads.
"""
function run_stiff_quartic(method::String, level::Integer, h; T=30.0, num_batches)
    batches = Vector{Tuple{NTuple{12,Float64},NTuple{12,Float64},Int}}(undef, num_batches)
    kind = Val(Symbol(method))
    Threads.@threads for b in 1:num_batches
        batches[b] = stiff_quartic_batch(kind, h, T, stiff_quartic_seed(method, level, b))
    end
    trajectories = num_batches * STIFF_QUARTIC_BATCH
    failed = sum(b[3] for b in batches)
    n = trajectories - failed
    s = [sum(b[1][k] for b in batches) for k in 1:12]
    s2 = [sum(b[2][k] for b in batches) for k in 1:12]
    return (mean=s ./ n, se=sqrt.(max.(s2 .- s .^ 2 ./ n, 0.0) ./ ((n - 1) * n)),
            trajectories=trajectories, failed=failed)
end

# ---------------------------------------------------------------------------
# Stability of EM with constant diffusion Σ = I
# ---------------------------------------------------------------------------
"""
    stiff_quartic_survival(level, h; T=30.0, trajectories=128)

Number of Euler–Maruyama trajectories with *constant* diffusion Σ = I (started from exact draws of ρ)
that stay finite up to time `T`.
"""
function stiff_quartic_survival(level::Integer, h; T=30.0, trajectories=128)
    nsteps = round(Int, T / h)
    survived = zeros(Bool, trajectories)
    Threads.@threads for r in 1:trajectories
        rng = Xoshiro(111_261_110 + 10_000level + r)
        z = stiff_quartic_exact_sample(rng)
        for _ in 1:nsteps
            z = z .- h .* stiff_quartic_gradV(z) .+ sqrt(2h) .* ntuple(_ -> randn(rng), Val(6))
            all(isfinite, z) || break
        end
        survived[r] = all(isfinite, sq_observables(z))
    end
    return count(survived)
end
