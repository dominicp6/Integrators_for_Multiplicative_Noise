# Integrators for Multiplicative Noise

*Brownian dynamics integrators for multiplicative noise, implemented in Julia.*

This codebase was developed for the paper "Efficient Langevin sampling with position-dependent diffusion" - Read the paper [here](https://arxiv.org/abs/2501.02943). 
This codebase is also an extension of [this repo](https://github.com/dominicp6/Transforms-For-Brownian-Dynamics), which was developed for the paper "Numerical Methods with Coordinate Transforms for Efficient Brownian Dynamics Simulations" - Read the paper [here](https://arxiv.org/abs/2307.02913).

If you use this work, please use the following citations:

```
@article{bronasco2025efficient,
  title={Efficient Langevin sampling with position-dependent diffusion},
  author={Bronasco, Eugen and Leimkuhler, Benedict and Phillips, Dominic and Vilmart, Gilles},
  journal={arXiv preprint arXiv:2501.02943},
  year={2025}
}
```
```
@article{phillips2025numerics,
  title={Numerics with coordinate transforms for efficient Brownian dynamics simulations},
  author={Phillips, Dominic and Leimkuhler, Benedict and Matthews, Charles},
  journal={Molecular Physics},
  volume={123},
  number={7-8},
  pages={e2347546},
  year={2025},
  publisher={Taylor \& Francis}
}
```

## Motivation
Numerical integrators of Stochastic Differential Equations (SDEs) work well for constant (additive) noise but often lose performance, or fail to converge, for variable (multiplicative) noise. 
**Brownian dynamics** is one of the most important classes of SDE processes, with applications across the physical, biological, and data-driven sciences. 
We develop a new, second-order integrator for the invariant measure for Brownian dynamics with multiplicative noise. The codebase includes implementations of other common integrators for comparison.

## Repository layout

```
src/                         Julia package IntegratorsForMultiplicativeNoise
  integrators.jl             EM, LMd, LM, PVD-2, RK4 splitting (1D, 2D, ND)
  noise_integrators.jl       MT2 and W2Ito1 weak-order-2 noise integrators
  potentials.jl, diffusion_tensors.jl, paper_problems.jl
  invariant_measure.jl       exact reference values (bin probabilities, observables)
  experiments.jl             experiment drivers shared by the scripts below
  stiff_quartic.jl           problem, specialised integrators and drivers of Section 5.4
experiments/                 one script per subsection of Section 5
  section_5_1_one_dimension.jl   -> Figure 2
  section_5_2_two_dimensions.jl  -> Figure 3
  section_5_3_ring_potential.jl  -> Figure 4
  section_5_4_stiff_quartic.jl   -> Figure 5 (and the stability check)
plotting/make_figures.py     draws Figures 2-5 from cached or fresh data
data/paper/                  cached data behind the figures in the paper
```

Method names in the paper and in the code:

| Paper | Code (1D / 2D / ND) |
|---|---|
| EM | `euler_maruyama1D` / `euler_maruyama2D` / `euler_maruyamaND` |
| LMd | `lmd_1D` / `lmd_2D` / `lmd_ND` |
| LMt | `leimkuhler_matthews1D` applied to the time-rescaled problem |
| RK4[W2Ito1], RK4[MT2] | `rk4_1D` / `rk4_2D` / `rk4_ND` with `W2Ito1_*` or `MT2_*` |
| PVD-2[W2Ito1], PVD-2[MT2] | `pvd2_1D` / `pvd2_2D` / `pvd2_ND` with `W2Ito1_*` or `MT2_*` |

In the code the diffusion *factor* Σ is called `D`; the SDE is
dX = [-ΣΣᵀ∇V + (σ²/2) div(ΣΣᵀ)] dt + σ Σ dW, with invariant density ∝ exp(-2V/σ²).

## Installation

Requirements: Julia ≥ 1.9 and, for the figures, Python 3 with numpy and matplotlib.

```bash
git clone https://github.com/dominicp6/Integrators_for_Multiplicative_Noise
cd Integrators_for_Multiplicative_Noise
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # Julia dependencies (ForwardDiff, QuadGK)
pip install -r plotting/requirements.txt              # numpy, matplotlib
```

All commands below are run from the repository root.

## Replicating the figures of Section 5

There are two ways to replicate the figures:

1. **From the cached data** (seconds): plot the data that were used for the paper.
2. **From scratch**: re-run the simulations, then plot. At the paper's settings these are
   cluster-scale computations; every script also has a `--quick` mode that runs in seconds,
   which checks the whole pipeline (at much lower accuracy).

### Option 1: from the cached data

```bash
python plotting/make_figures.py                 # -> figures/paper/figure{2,3,4,5}_*.pdf/.png
```

| Figure | Section | Cached data |
|---|---|---|
| Figure 2 | 5.1 One dimension | `data/paper/fig2_1D/{quadratic,quartic,double_well}/` |
| Figure 3 (C, D) | 5.2 Two dimensions | `data/paper/fig3_2D/{isotropic,anisotropic}/` |
| Figure 4 | 5.3 Ring potential | `data/paper/fig4_ring/{d10,d100}/` |
| Figure 5 (B, C) | 5.4 Stiff quartic | `data/paper/fig5_stiff_quartic/{V,omega1r1sq}/` |

Panels (A, B) of Figure 3 and (A) of Figure 5 (potential and diffusion field) are drawn analytically.
Each CSV has columns `stepsize,mean,std[,max,min]` (error statistics over independent repeats/jobs;
for Figure 5, the error of the ensemble mean and its standard error).

### Option 2: from scratch

Each script writes summary CSVs into `results/` (or `results_quick/` with `--quick`), in the
same layout as `data/paper/`. Afterwards plot with

```bash
python plotting/make_figures.py --source results          # -> figures/results/
```

Use `-t <n>` to give Julia `n` threads (parallelism is over independent repeats / trajectories).
All runs are seeded and therefore reproducible for a given number of repeats/jobs.

**Quick check of the whole pipeline (~1 minute in total, mostly compilation):**

```bash
julia --project=. -t 4 experiments/section_5_1_one_dimension.jl --quick
julia --project=. -t 4 experiments/section_5_2_two_dimensions.jl --quick --jobs 1-2
julia --project=. experiments/section_5_2_two_dimensions.jl --quick --summarise
julia --project=. -t 4 experiments/section_5_3_ring_potential.jl --quick
julia --project=. -t 4 experiments/section_5_4_stiff_quartic.jl --quick
python plotting/make_figures.py --source results_quick
```

The quick figures are not expected to look like the paper's (short trajectories, few samples).

#### Section 5.1 — Figure 2 (one dimension)

```bash
julia --project=. -t 12 experiments/section_5_1_one_dimension.jl \
      [--potential quadratic,quartic,double_well] [--method EM,LMd,LMt,RK4_W2Ito1,PVD2_MT2,PVD2_W2Ito1]
```

Potentials V = x²/2, x⁴/4 with Σ = 3/2 + cos(x)/2, and V = x²/2 + sin(1+3x) with Σ = exp(V/4).
For each method: 12 trajectories (one per thread) of length T = 5×10⁷, started from N(0,1);
stepsizes 10⁻²·10^(0.1k) up to the largest stable stepsize shown in the paper; error (31) with
30 bins on [-5, 5]. LMt is plotted against the effective stepsize h⟨dt/dτ⟩. Each
(potential, method) pair needs many CPU-hours, so run the pairs as separate jobs.

#### Section 5.2 — Figure 3 (quadruple well, finite-time ensembles)

```bash
# 12 independent jobs per (diffusion, method); each job = 10^5 trajectories per stepsize
julia --project=. -t 12 experiments/section_5_2_two_dimensions.jl --jobs 1-12 \
      [--diffusion isotropic,anisotropic] [--method EM,LMd,RK4_W2Ito1,PVD2_MT2,PVD2_W2Ito1]
julia --project=. experiments/section_5_2_two_dimensions.jl --summarise
```

Σ₁ (Moro–Cardin, `isotropic`) and Σ₂ = I − xxᵀ/(2‖x‖²+1) (`anisotropic`); stepsizes
10^range(−2, −0.1, length=20), T = 30. Each job draws starting points x₀ ~ N(0, I), runs
each to time 30 (burn-in) and then 100 independent trajectories of length 30 from each
burnt-in point; trajectories leaving [−12, 12]² are discarded. The plotted error is
|pooled mean of ‖X_T‖² − E_ρ‖x‖²|, the band the standard error across jobs.
Jobs are independent, so `--jobs` can be split over a SLURM array (see below).

#### Section 5.3 — Figure 4 (ring potential, d = 10 and d = 100)

```bash
julia --project=. -t 12 experiments/section_5_3_ring_potential.jl [--dim 10,100] [--method EM,LMd,RK4_MT2,PVD2_MT2]
```

V = 25(1 − ‖x‖)², Σ = I − xxᵀ/(2‖x‖²), 12 repeats, T = 10⁶ (d = 10) and T = 10⁴ (d = 100),
stepsizes 10^range(−1.8, −0.8, length=10), MT2 noise integrator.

#### Section 5.4 — Figure 5 (stiff quartic potential)

```bash
julia --project=. -t 12 experiments/section_5_4_stiff_quartic.jl [--method EM,PVD2_MT2,PVD2_W2Ito1]
julia --project=. -t 12 experiments/section_5_4_stiff_quartic.jl --stability   # constant-diffusion check
```

V = ½ Σⱼ (xⱼ² + ωⱼ² rⱼ²) + ½ (x₁x₂ + x₂x₃) with rⱼ = yⱼ − aⱼxⱼ², ω = (5, 15, 45), a = (0.6, 0.8, 1), in
d = 6; Σ is the symmetric square root of the blockwise inverse Gauss–Newton matrix, and σ = √2.
Stepsizes 0.2/2ᵏ, k = 0..5, with 10⁵ trajectories at the three largest and 2×10⁶ at the three
smallest. Each trajectory starts from an exact draw of the invariant distribution and is observed
once, at T = 30 (post-processed for PVD-2). The figure shows the errors of ⟨V⟩ (exact value 3) and
⟨25 r₁²⟩ (exact value 1), with bands of one standard error; `raw/` has the signed means of all
twelve recorded observables. The cached runs took about 1.5 CPU-hours in total.

`--stability` counts how many of 128 Euler–Maruyama trajectories with constant diffusion Σ = I
stay finite up to T = 30. In the cached result (`stability_constant_diffusion.csv`) none does at any
stepsize of Figure 5, and h = 2.5×10⁻⁵ is the largest tested stepsize at which all do.

### Running on a cluster

The scripts take their work split from the command line, so a SLURM array is enough. Example
for Section 5.2 (one array task per job id):

```bash
#!/bin/bash
#SBATCH --array=1-12
#SBATCH --cpus-per-task=12
#SBATCH --time=24:00:00
julia --project=. -t $SLURM_CPUS_PER_TASK experiments/section_5_2_two_dimensions.jl \
      --diffusion anisotropic --method PVD2_MT2 --jobs $SLURM_ARRAY_TASK_ID
```

For Sections 5.1, 5.3 and 5.4 submit one job per `--potential`/`--dim` (5.1, 5.3) and `--method`.

## Contributing

We welcome contributions! Fork the repository, create a branch for your feature or bug fix,
commit your changes and open a pull request.

### Brownian Dynamics
Brownian dynamics is defined through an Ito stochastic differential equation (SDE), which in one dimension reads

$$
    dx_t = - D(x_t) \frac{dV(x_t)}{dx}dt + kT \frac{d D(x_t)}{dx}dt + \sqrt{2 kT D(x_t)} dW_t,
$$

where $`t \in \mathbb{R}_{>0}`$ is time, $`x_t \in \mathbb{R}`$ is the state variable, $`W_t`$ is a one-dimensional Wiener process, $`V : \mathbb{R} \xrightarrow{} \mathbb{R}`$ is a potential energy function, $`D : \mathbb{R} \xrightarrow{} \mathbb{R}_{>0}`$ is the diffusion coefficient, $`k`$ is the Boltzmann constant and $`T`$ is the temperature in degrees Kelvin. Note that the diffusion coefficient $`D(x)`$ is a function of $x$ which means that we have configuration-dependent noise, also known as multiplicative noise. 

In higher dimensions, 

$$
   d\mathbf{X}_t = -(\Sigma(\mathbf{X}_t)\Sigma(\mathbf{X}_t)^T) \nabla V(\mathbf{X}_t) dt + kT \text{div}(\Sigma\Sigma^T)(\mathbf{X}_t) dt + \sqrt{2 kT} \Sigma(\mathbf{X}_t)d\mathbf{W}_t,
$$

where $`\mathbf{X}_t \in \mathbb{R}^n`$ is the state variable, $`\mathbf{W}_t`$ is an n-dimensional Wiener process, $`V: \mathbb{R}^n \xrightarrow{} \mathbb{R}`$ is a potential function, and $`\Sigma\Sigma^T: \mathbb{R}^n \xrightarrow{} \mathbb{R}^n \times \mathbb{R}^n`$ is a configuration-dependent diffusion tensor that is everywhere positive definite.

We assume that $`V`$ is confining in a way that ensures ergodicity of the dynamics and, therefore, there exists a unique invariant distribution $`\rho(\mathbf{X})`$ - a probability distribution that does not change under the process dynamics. For Brownian dynamics, the invariant distribution is the canonical ensemble; $`\rho(\mathbf{X}) \propto \exp{\left(- V(\mathbf{X})/kT\right)}`$. Another consequence of ergodicity is that the long-time time averages converge to phase-space averages, i.e.

$$
\int_{\mathbb{R}^n} f(\mathbf{X})\rho(\mathbf{X})d\mathbf{X} = \lim_{T \rightarrow \infty} \frac{1}{T} \int_{t=0}^T f(\mathbf{X}_t)dt,
$$

for reasonably well-behaved functions $`f: \mathbb{R}^n \rightarrow \mathbb{R}`$.

### Second-Order Post-Processor Method For Variable Diffusion

**Definition (PVD-2):** The Second-Order Post-processed method for Variable Diffusion (PVD-2) is an integrator for Brownian dynamics. It is defined as:

$$
X_{n+1} = X_n + hF(Y_n) + \hat\Phi^\Sigma_h \left(X_n + \frac{1}{4} h F(Y_{n-1}); \xi_n\right),
$$

$$
Y_n = X_n + \frac{1}{2} \sqrt{h} \sigma \Sigma(X_n) \xi_n, \quad \text{with } Y_{-1} = X_0,
$$

where $\xi_n \sim \mathcal{N}(0, I_d)$ are independent standard Gaussian vectors, $F = -(\Sigma\Sigma^\top)\nabla V + \frac{\sigma^2}{2} \nabla \cdot (\Sigma\Sigma^\top)$ is the drift term, and $\Phi_h^\Sigma(X_n; \xi_n) = X_n + \hat{\Phi}_h^\Sigma(X_n; \xi_n)$ is any one-step integrator of weak order 2, applied to the pure-noise system:

$$
dX = \sigma \Sigma(X) \, dW.
$$

**Theorem:** Under smoothness and ergodicity assumptions, the PVD-2 scheme achieves **second-order accuracy** for the invariant measure. For any smooth test function $\phi$:

$$
\left| \lim_{N\rightarrow +\infty} \mathrm{a.s.}
\frac{1}{N+1} \sum^N_{n=0} \phi(Y_n) - \int_{\mathbb{R}^d} \phi(x) \, d\pi(x) \right| \leq Ch^2
$$

**Proof Sketch:** Proving this theorem directly is exceptionally difficult due to the complexity of the integrator's error expansion. The proof relies on the modern algebraic framework of **exotic aromatic B-series**. This technique translates complex differential operators (which describe the error of the integrator) into simpler combinatorial objects (decorated trees). By showing that the error terms, represented as trees, cancel out when averaged over the invariant distribution, we prove the method's second-order accuracy without a brute-force calculation. The full details can be found in our accompanying paper.



