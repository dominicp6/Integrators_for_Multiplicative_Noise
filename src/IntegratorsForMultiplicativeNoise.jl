"""
Integrators for Brownian dynamics with multiplicative noise, and the experiment
drivers used for Section 5 of "Langevin sampling with position-dependent diffusion".

Method names in the code vs the paper:

| paper          | code                                                           |
|----------------|----------------------------------------------------------------|
| EM             | `euler_maruyama1D` / `euler_maruyama2D` / `euler_maruyamaND`   |
| LMd            | `lmd_1D` / `lmd_2D` / `lmd_ND`                 |
| LMt            | `leimkuhler_matthews1D` applied with a time transformation     |
| RK4[noise]     | `rk4_1D` / `rk4_2D` / `rk4_ND` with the noise integrator |
| PVD-2[noise]   | `pvd2_1D` / `pvd2_2D` / `pvd2_ND` with the noise integrator     |
| MT2, W2Ito1    | `MT2_1D`, `MT2_2D`, `MT2_ND`, `W2Ito1_1D`, `W2Ito1_2D`          |
"""
module IntegratorsForMultiplicativeNoise

using LinearAlgebra, Random, Statistics
using ForwardDiff, QuadGK

include("calculus.jl")
include("potentials.jl")
include("diffusion_tensors.jl")
include("noise_integrators.jl")
include("integrators.jl")
include("paper_problems.jl")
include("invariant_measure.jl")
include("experiments.jl")
include("stiff_quartic.jl")

# integrators (paper names in the module docstring)
export euler_maruyama1D, lmd_1D, leimkuhler_matthews1D, pvd2_1D, rk4_1D
export euler_maruyama2D, lmd_2D, pvd2_2D, rk4_2D
export euler_maruyamaND, lmd_ND, pvd2_ND, rk4_ND
export MT2_1D, W2Ito1_1D, MT2_2D, W2Ito1_2D, MT2_ND
# problems
export q2Potential, q4Potential, softWell1D, softQuadrupleWell2D
export Dconst1D, Dcosperturb1D, DexpSoftWell1D, DmoroCardin, Danisotropic
export ring_V, ring_gradV, ring_D, ring_D_column, ring_div_DDT, ring_expected_square_norm, square_norm
export STIFF_QUARTIC_OBSERVABLES, run_stiff_quartic, stiff_quartic_survival
# calculus / reference values
export differentiate1D, differentiate2D, symbolic_matrix_divergence2D
export exact_bin_probabilities_1D, exact_expectation_2D, time_rescaling_factor_1D
# experiments and I/O
export run_long_time_1D, run_finite_time_2D_job, summarise_finite_time_2D, run_long_time_ND
export write_summary_csv, write_raw_csv, write_csv, read_csv, parse_cli, select_keys, parse_job_ids

end # module
