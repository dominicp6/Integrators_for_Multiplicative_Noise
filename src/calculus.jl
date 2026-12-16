#=
Derivatives of the potential and diffusion needed by the integrators.

The functions keep the names used throughout the original code base, but are
implemented with forward-mode automatic differentiation (ForwardDiff) instead
of Symbolics. Both are exact up to floating-point rounding; ForwardDiff avoids a
very heavy dependency.

Conventions (as in the integrators):
  * 1D:  `D` is the diffusion factor Σ(x) (a scalar), the diffusion tensor is D(x)^2.
  * 2D:  functions take two scalar arguments `f(x, y)`, `D(x, y)` is a 2x2 matrix.
=#

"""
    differentiate1D(f)

Return the derivative `x -> f'(x)` of a scalar function of one variable.
"""
function differentiate1D(f)
    return x -> ForwardDiff.derivative(f, x)
end

"""
    differentiate2D(f)

Return the gradient `(x, y) -> ∇f(x, y)` (a 2-vector) of a scalar function of two variables.
"""
function differentiate2D(f::Function)
    g = q -> f(q[1], q[2])
    return (x, y) -> ForwardDiff.gradient(g, [x, y])
end

"""
    symbolic_matrix_divergence2D(M)

Return `(x, y) -> div M(x, y)`, the vector whose i-th entry is the divergence of
the i-th row of the 2x2 matrix field `M`, i.e. (div M)_i = Σ_j ∂_j M_ij.
(The name is kept from the original Symbolics-based implementation.)
"""
function symbolic_matrix_divergence2D(M)
    Mvec = q -> vec(M(q[1], q[2]))       # column-major: [M11, M21, M12, M22]
    return (x, y) -> begin
        J = ForwardDiff.jacobian(Mvec, [x, y])   # J[k, j] = ∂_j vec(M)_k
        # row 1: ∂_1 M11 + ∂_2 M12 ; row 2: ∂_1 M21 + ∂_2 M22
        [J[1, 1] + J[3, 2], J[2, 1] + J[4, 2]]
    end
end
