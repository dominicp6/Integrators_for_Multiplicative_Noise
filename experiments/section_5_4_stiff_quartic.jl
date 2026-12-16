#=
Section 5.4 (Figure 5): stiff quartic potential with approximate Gauss–Newton diffusion.

*** PLACEHOLDER — to be filled in by a co-author. ***

The experiment of Section 5.4 is not yet part of this repository. To integrate it
with the rest of the replication pipeline, please follow the conventions of the
other sections:

  * Usage:  julia --project=. -t auto experiments/section_5_4_stiff_quartic.jl [--quick] [--out DIR]
            (`--quick` should finish in seconds and is used as a smoke test.)
  * Problem (paper, eq. (34)–(35)): d = 6, z = (x1, y1, x2, y2, x3, y3), ε = 0.5,
    ω = (5, 15, 45), a = (0.6, 0.8, 1), σ = √2; blockwise Σ_j, (div D)_j and F_j as in the paper.
    Note: the rest of the code base uses ρ ∝ exp(-2V/σ²) with the drift
    -DDᵀ∇V + (σ²/2) div(DDᵀ); σ = √2 gives ρ ∝ exp(-V).
  * Methods: EM and PVD-2[MT2], PVD-2[W2Ito1] (one modified-force evaluation per step).
  * Protocol: trajectories initialised from the exact invariant distribution, values
    averaged at T = 30 (post-processed values for PVD-2); stepsizes h = 0.2/2^k,
    k = 0..5; 1e5 trajectories at the three largest stepsizes, 2e6 at the three smallest.
  * Output (read by plotting/make_figures.py, which skips Figure 5 if absent):
        <out>/fig5_stiff_quartic/V/<method>.csv          observable V   (exact mean 3)
        <out>/fig5_stiff_quartic/omega1r1sq/<method>.csv observable 25 r1² (exact mean 1)
    with header `stepsize,mean,std` where `mean` is the absolute error of the
    ensemble mean and `std` its standard error; <method> ∈ EM, PVD2_MT2, PVD2_W2Ito1.
  * Cached data used for the paper should go in data/paper/fig5_stiff_quartic/ (same layout).

Helpers available from the package: write_csv, write_summary_csv, parse_cli,
MT2_ND (noise integrator), and the integrator implementations in src/integrators.jl.
=#

error("Section 5.4 (stiff quartic potential) is not implemented yet — see the comment at the top of " *
      "experiments/section_5_4_stiff_quartic.jl.")
