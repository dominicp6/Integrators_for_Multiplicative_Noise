#!/usr/bin/env python3
"""
Draw Figures 2-5 of "Langevin sampling with position-dependent diffusion" (Section 5).

    python plotting/make_figures.py                       # from the cached paper data (data/paper)
    python plotting/make_figures.py --source results      # from fresh runs (results/)
    python plotting/make_figures.py --source results_quick
    python plotting/make_figures.py --data-dir DIR --out figures/custom

Every data directory has the layout written by the experiment scripts:

    fig2_1D/{quadratic,quartic,double_well}/<method>.csv
    fig3_2D/{isotropic,anisotropic}/<method>.csv
    fig4_ring/{d10,d100}/<method>.csv
    fig5_stiff_quartic/{V,omega1r1sq}/<method>.csv

with columns `stepsize,mean,std[,max,min]`. Missing figures/methods are skipped.
Styling, guide lines and shading follow the notebooks used to make the paper figures.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# method file name -> (legend label, colour, marker); dict order = legend order
METHODS = {
    "EM": ("EM", "#d62728", "o"),
    "LMd": ("LMd", "#1f77b4", "^"),
    "LMt": ("LMt", "#8c564b", "."),
    "RK4_W2Ito1": ("RK4[W2Ito1]", "#2ca02c", "s"),
    "RK4_MT2": ("RK4[MT2]", "#2ca02c", "s"),
    "PVD2_MT2": ("PVD-2[MT2]", "#ff7f0e", "D"),
    "PVD2_W2Ito1": ("PVD-2[W2Ito1]", "#9467bd", "x"),
}


def load(path):
    """Return dict of columns from a `stepsize,mean,std[,max,min]` csv, or None."""
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        header = f.readline().strip().split(",")
    data = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1))
    if data.size == 0:
        return None
    return {name: data[:, i] for i, name in enumerate(header)}


def plot_errors(ax, directory, guides, band="std", x_ticks=None, ylim=None, legend=False):
    """Error-vs-stepsize panel. guides = (log10 start, num points, gl1, gl2, l2 offset) or None."""
    plotted = 0
    for method, (label, colour, marker) in METHODS.items():
        d = load(os.path.join(directory, method + ".csv"))
        if d is None:
            continue
        h, mean, std = d["stepsize"], d["mean"], d["std"]
        ax.plot(h, mean, label=label, marker=marker, color=colour, markersize=5)
        if band == "minmax" and "min" in d:
            ax.fill_between(h, d["min"], mean + std, alpha=0.15, color=colour)
        else:
            ax.fill_between(h, mean - std, mean + std, alpha=0.15, color=colour)
        plotted += 1
    if plotted == 0:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")
        return False

    if guides is not None:
        start, num, gl1, gl2, l2_off = guides
        h1 = np.logspace(start, start + 0.1 * (num - 1), 10)
        h2 = np.logspace(start + 0.1 * l2_off, start + 0.1 * (l2_off + num - 1), 10)
        ax.plot(h1, gl1 * h1, color="black", linestyle="--", alpha=0.5)
        ax.plot(h2, gl2 * h2 ** 2, color="black", linestyle="--", alpha=0.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Stepsize, h", fontsize=16)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if x_ticks is not None:
        ax.xaxis.set_major_locator(FixedLocator(x_ticks))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(x_ticks, [f"{t:g}" for t in x_ticks])
    ax.tick_params(axis="both", which="major", labelsize=12)
    if legend:
        leg = ax.legend(fontsize=10)
        leg.get_frame().set_linewidth(0.0)
        leg.get_frame().set_facecolor((1, 1, 1, 0.01))
    return True


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.join(out_dir, name)}.pdf/.png")


# --------------------------------------------------------------------------- Figure 2
def figure2(data, out):
    base = os.path.join(data, "fig2_1D")
    if not os.path.isdir(base):
        return print("Figure 2: no data, skipped")
    panels = [  # (directory, title, guide-line parameters as in the paper notebook)
        ("quadratic", "Quadratic", (-2, 12, 0.02, 0.01, 0)),
        ("quartic", "Quartic", (-2, 10, 0.02, 0.03, 0)),
        ("double_well", "Double well", (-2, 10, 0.08, 0.03, 0)),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for i, (sub, title, guides) in enumerate(panels):
        plot_errors(axs[i], os.path.join(base, sub), guides, legend=(i == 2))
        axs[i].set_title(title, fontsize=20)
    axs[0].set_ylabel("Error", fontsize=16)
    fig.tight_layout()
    save(fig, out, "figure2_one_dimension")


# --------------------------------------------------------------------------- Figure 3
def quadruple_well(x, y):
    return np.sqrt(17 / 16 - 2 * x ** 2 + x ** 4) + np.sqrt(17 / 16 - 2 * y ** 2 + y ** 4)


def sigma_isotropic(x, y):  # Σ1, Moro–Cardin
    return np.eye(2) / (1.0 + 5.0 * np.exp(-(x ** 2 + y ** 2) / (2 * 0.3 ** 2)))


def sigma_anisotropic(x, y):  # Σ2 = I - x xᵀ / (2|x|² + 1)
    v = np.array([x, y])
    return np.eye(2) - np.outer(v, v) / (2 * v @ v + 1)


def plot_potential_and_diffusion(ax, sigma, scale=20, n_arrows=10, lim=1.5):
    """Potential contours with the eigenvectors of Σ(x) scaled by their eigenvalues."""
    g = np.linspace(-lim, lim, 100)
    X, Y = np.meshgrid(g, g)
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_over("white")
    ax.contourf(X, Y, quadruple_well(X, Y), levels=np.linspace(0, 3, 30), cmap=cmap,
                norm=plt.Normalize(0, 3), extend="both")
    s = np.linspace(-lim, lim, n_arrows)
    Xs, Ys = np.meshgrid(s, s)
    U = np.zeros((2,) + Xs.shape)
    V = np.zeros((2,) + Xs.shape)
    for i, xv in enumerate(s):
        for j, yv in enumerate(s):
            lam, vec = np.linalg.eigh(sigma(xv, yv))
            for k in range(2):
                U[k, j, i], V[k, j, i] = lam[k] * vec[:, k]
    for k, colour in enumerate(("blue", "red")):
        for sign in (1, -1):
            ax.quiver(Xs, Ys, sign * U[k], sign * V[k], color=colour, scale=scale)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x_1$", fontsize=16)
    ax.set_ylabel(r"$x_2$", fontsize=16, rotation=0)


def figure3(data, out):
    base = os.path.join(data, "fig3_2D")
    if not os.path.isdir(base):
        return print("Figure 3: no data, skipped")
    fig, axs = plt.subplots(2, 2, figsize=(11, 11))
    plot_potential_and_diffusion(axs[0, 0], sigma_isotropic)
    plot_potential_and_diffusion(axs[0, 1], sigma_anisotropic)
    guides = (-2, 12, 0.15, 0.02, 5)
    for k, sub in enumerate(("isotropic", "anisotropic")):
        plot_errors(axs[1, k], os.path.join(base, sub), guides, x_ticks=[0.01, 0.1, 1], legend=(k == 1))
    axs[1, 0].set_ylabel("Error", fontsize=16)
    for ax, t in zip(axs.flat, "ABCD"):
        ax.set_title(f"({t})", fontsize=18)
    fig.tight_layout()
    save(fig, out, "figure3_quadruple_well")


# --------------------------------------------------------------------------- Figure 4
def figure4(data, out):
    base = os.path.join(data, "fig4_ring")
    if not os.path.isdir(base):
        return print("Figure 4: no data, skipped")
    # stepsizes 10^(-1.8 + k/9); guide lines (slope-1, slope-2 coefficients) for d = 10 and d = 100
    start, ticks = -1.8, [0.02, 0.05, 0.1]
    g10, g100 = (0.8, 1.5), (30, 20)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    plot_errors(axs[0], os.path.join(base, "d10"), (start, 8, *g10, 0), x_ticks=ticks)
    plot_errors(axs[1], os.path.join(base, "d100"), (start, 8, *g100, 0), band="minmax",
                ylim=(4e-5, 100), x_ticks=ticks, legend=True)
    axs[0].set_title(r"$d = 10$", fontsize=18)
    axs[1].set_title(r"$d = 100$", fontsize=18)
    axs[0].set_ylabel("Error", fontsize=16)
    fig.tight_layout()
    save(fig, out, "figure4_ring_potential")


# --------------------------------------------------------------------------- Figure 5
def plot_stiff_quartic_slice(fig, ax):
    """V(x1, y1, 1, 0.8, 0, 0) with ±0.12 times the two columns of the block Σ_1."""
    a, omega, eps = 0.6, 5.0, 0.5
    X, Y = np.meshgrid(np.linspace(-2, 2, 601), np.linspace(-0.75, 3.25, 601))
    V = 0.5 * (X ** 2 + omega ** 2 * (Y - a * X ** 2) ** 2) + eps * X + 0.5
    contours = ax.contourf(X, Y, V, levels=np.linspace(0, np.sqrt(160), 33) ** 2, cmap="RdBu_r",
                           norm=PowerNorm(0.5, vmin=0, vmax=160), alpha=0.65)
    Xs, Ys = np.meshgrid(np.linspace(-1.8, 1.8, 9), np.linspace(-0.5, 3, 10))
    # principal square root of D_1 = [1 c; c c²+ω⁻²]
    c, w = 2 * a * Xs, 1 / omega
    s = 0.12 / np.sqrt(1 + c ** 2 + w ** 2 + 2 * w)
    columns = ((s * (1 + w), s * c), (s * c, s * (c ** 2 + w ** 2 + w)))
    for (U, W), colour in zip(columns, ("blue", "red")):
        for sign in (1, -1):
            ax.quiver(Xs, Ys, sign * U, sign * W, color=colour, angles="xy", scale_units="xy", scale=1,
                      width=0.004, headwidth=3.5, headlength=4.5)
    ax.set(xlim=(-2, 2), ylim=(-0.75, 3.25), xticks=[-2, 0, 2], yticks=[0, 1, 2, 3])
    ax.set_xlabel(r"$x_1$", fontsize=16)
    ax.set_ylabel(r"$y_1$", fontsize=16)
    ax.tick_params(axis="both", which="major", labelsize=12)
    bar = fig.colorbar(contours, ax=ax, ticks=[0, 10, 40, 90, 160], pad=0.03)
    bar.ax.set_title(r"$V$", fontsize=12)


def figure5(data, out):
    base = os.path.join(data, "fig5_stiff_quartic")
    if not os.path.isdir(base):
        return print("Figure 5: no data, skipped")
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    plot_stiff_quartic_slice(fig, axs[0])
    for ax, observable in zip(axs[1:], ("V", "omega1r1sq")):
        # where the band reaches below zero, it is cut off at the bottom of the log axis
        plot_errors(ax, os.path.join(base, observable), guides=None, legend=(observable == "V"))
        pvd2 = load(os.path.join(base, observable, "PVD2_MT2.csv"))
        if pvd2 is not None and 0.05 in pvd2["stepsize"]:
            # slope-2 guide, a factor 2 above PVD-2[MT2] at h = 0.05
            h = np.array([0.00625, 0.05])
            ax.plot(h, 2 * pvd2["mean"][pvd2["stepsize"] == 0.05] * (h / 0.05) ** 2,
                    color="black", linestyle="--", alpha=0.5)
        ax.set_ylabel("Error", fontsize=16)
    for ax, t in zip(axs, "ABC"):
        ax.set_title(f"({t})", fontsize=18)
    fig.tight_layout()
    save(fig, out, "figure5_stiff_quartic")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="paper",
                   help="'paper' (cached data in data/paper), or a results directory name such as "
                        "'results' or 'results_quick' (default: paper)")
    p.add_argument("--data-dir", help="explicit data directory (overrides --source)")
    p.add_argument("--out", help="output directory (default: figures/<source>)")
    p.add_argument("--figures", default="2,3,4,5", help="comma-separated subset, e.g. 2,4")
    a = p.parse_args(argv)

    data = a.data_dir or (os.path.join(REPO, "data", "paper") if a.source == "paper"
                          else os.path.join(REPO, a.source))
    if not os.path.isdir(data):
        sys.exit(f"Data directory {data} does not exist")
    out = a.out or os.path.join(REPO, "figures", os.path.basename(os.path.normpath(a.data_dir or a.source)))
    print(f"Reading {data}\nWriting to {out}")
    wanted = set(a.figures.split(","))
    if "2" in wanted:
        figure2(data, out)
    if "3" in wanted:
        figure3(data, out)
    if "4" in wanted:
        figure4(data, out)
    if "5" in wanted:
        figure5(data, out)


if __name__ == "__main__":
    main()
