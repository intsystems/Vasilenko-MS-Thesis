#!/usr/bin/env python3
"""Generate paper figures from analytic bounds and saved training results.

Figures 1, 2, 3 and 5 use formulas from the paper. Figure 4 reads the per-seed
results from train_sink_blocks.py.

Usage:
    python make_figures.py
    python make_figures.py --outdir out
    python make_figures.py --results results/trained_sink_blocks.csv

Requires numpy and matplotlib (see requirements.txt).
"""
import argparse
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path

BLUE = "#1976b9"
ORANGE = "#b65c20"
GREEN = "#27845a"
GREY = "#808080"

# Omit PDF metadata that can vary between runs.
PDF_METADATA = {"CreationDate": None, "Creator": None, "Producer": None}

SERIF_STYLE = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.35,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}

SANS_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 11,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


# Closed-form quantities from the paper

def sink_lower(T, kappa, d):
    """L_s, eq. (10): sink lower bound (QK certificate + MLP bound)."""
    return 2 * kappa * (T - 1) / np.sqrt(d) + (T - 1) / np.sqrt(2)


def sink_qk_construction(T, kappa, d):
    """Balanced QK cost of the router A_s, eq. (14)."""
    return 4 * kappa * (T - 2 + 2 * np.sqrt(2)) / np.sqrt(d)


def sink_vo_construction(T):
    """Balanced VO cost of the rank-T projector, eq. (15)."""
    return 2.0 * T


def sink_mlp_construction(T):
    """Balanced MLP cost of the sink construction (Section 4)."""
    return 2 * np.sqrt(2) * (T + 1)


def sink_upper(T, kappa, d):
    """U_s, eq. (11): cost of the explicit sink construction."""
    return sink_qk_construction(T, kappa, d) + sink_vo_construction(T) + sink_mlp_construction(T)


def diag_qk_lower(T, kappa, d):
    """Left-hand side of eq. (16): diagonal query-key lower bound."""
    return 2 * kappa / np.sqrt(d) * np.sqrt(2 * T * (T ** 2 - 1) / 3)


def gram_bound(delta, eta):
    """Right-hand side of eq. (19) divided by T - 1."""
    return np.maximum(np.sqrt(1 - delta) - eta, 0.0) / np.sqrt(2 * (1 + delta))


def polygon_qk_construction(T, kappa, d):
    """Exact QK cost of the polygon router, eq. (28)."""
    theta = 2 * np.pi / T
    L = np.maximum(kappa / (1 - np.cos(theta)), kappa / np.cos(theta))
    c = (L + kappa) / 2
    return 4 / np.sqrt(d) * (2 * L + np.sqrt(2) * c)


def polygon_qk_lower(T, kappa, d):
    """QK lower bound on the regular polygon, eq. (26)."""
    theta = 2 * np.pi / T
    return 2 * np.sqrt(2) * kappa / (np.sqrt(d) * (1 - np.cos(theta)))


POLYGON_MLP_CONSTRUCTION = 2 * np.sqrt(110)  # Theorem 6.3
POLYGON_MLP_LOWER = np.sqrt(2)               # Theorem 6.1 with r = 2


def shift_ratio(rho, T):
    """Eq. (40): ||YH||_op / ||P||_op for the shift u = -rho * p_1."""
    s = np.sqrt(1 + rho ** 2)
    return np.sqrt(((T - 1) * (1 + rho / s) ** 2 + s ** -2) / T)


def shift_limit(T):
    """L_T, eq. (41): the limit of eq. (40) as rho -> 1."""
    return np.sqrt(((T - 1) * (1 + 1 / np.sqrt(2)) ** 2 + 0.5) / T)


# Helpers

def new_figure(width_pt, height_pt):
    return plt.figure(figsize=(width_pt / 72, height_pt / 72))


def axes_pt(fig, left, bottom, width, height):
    """Place axes in points (1/72 inch) from the figure's lower-left corner."""
    w, h = fig.get_size_inches() * 72
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.savefig(path, metadata=PDF_METADATA)
    plt.close(fig)
    print("wrote", path)


# Figure 1: routing patterns and the cost split at T = 128

def routing_matrix(roles, pattern):
    """0 = admissible key, 1 = not causal, 2 = attended key."""
    n = len(roles)
    m = np.zeros((n, n))
    m[np.triu_indices(n, k=1)] = 1
    for t, role in enumerate(roles):
        if t == 0:
            key = 0                      # BOS attends itself
        elif role == "C":
            key = t - 1 if t >= 2 else t  # predecessor (self at position one)
        else:
            key = 0 if pattern == "sink" else t
        m[t, key] = 2
    return m


def figure1(outdir):
    T, kappa = 128, 4.0
    d = T + 4
    roles = ["BOS", "D", "C", "D", "D", "C", "D", "C", "D"]
    labels = ["BOS"] + [rf"${r}_{{{t}}}$" for t, r in enumerate(roles) if t > 0]
    cmap = ListedColormap(["#ffffff", "#eeeeee", BLUE])

    with plt.rc_context(SERIF_STYLE):
        fig = new_figure(486.0, 154.8)

        panels = [
            ("sink", "(a) Sink routing", 35.92882),
            ("diagonal", "(b) Diagonal routing", 186.534414),
        ]
        for pattern, title, left in panels:
            ax = axes_pt(fig, left, 33.65649, 105.14327, 105.14327)
            ax.imshow(routing_matrix(roles, pattern), cmap=cmap, vmin=0, vmax=2,
                      interpolation="nearest")
            ax.set_xticks(range(len(roles)), labels, rotation=90)
            ax.set_yticks(range(len(roles)), labels)
            ax.tick_params(length=0, pad=3)
            ax.set_xlabel("key")
            ax.set_ylabel("query")
            ax.set_title(title)

        ax = axes_pt(fig, 340.773928, 33.65649, 142.225832, 105.14327)
        parts = [
            ("query-key", sink_qk_construction(T, kappa, d), BLUE),
            ("value-output", sink_vo_construction(T), GREY),
            ("MLP", sink_mlp_construction(T), ORANGE),
        ]
        bottom = 0.0
        for name, value, color in parts:
            ax.bar(0, value, width=0.58, bottom=bottom, color=color, label=name)
            bottom += value
        diag = diag_qk_lower(T, kappa, d)
        ax.bar(1, diag, width=0.58, color=BLUE, hatch="///", edgecolor="white", linewidth=0.6)
        for x, total in ((0, bottom), (1, diag)):
            ax.annotate(f"{total:.1f}", (x, total), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks([0, 1], ["sink\nconstruction", "diagonal\nQK lower bound"])
        ax.set_ylim(0, 1350)
        ax.set_yticks(np.arange(0, 1201, 200))
        ax.set_ylabel("Parameter cost")
        ax.grid(axis="y", alpha=0.15)
        ax.legend(loc="upper left", fontsize=6.8, handlelength=1.2, borderaxespad=0.3,
                  labelspacing=0.25)
        ax.set_title(rf"(c) $T={T}$, $\kappa={kappa:g}$, $d={d}$")

        save(fig, outdir, "fig1_patterns_costs.pdf")


# Figure 2: full-cost bounds and the Gram-robustness guarantee

def figure2(outdir):
    kappa = 4.0
    T = np.arange(3, 1001)
    d = T + 4

    with plt.rc_context(SERIF_STYLE):
        fig = new_figure(234.0, 216.0)

        ax = axes_pt(fig, 38.578365, 137.922115, 185.921395, 62.077645)
        upper = sink_upper(T, kappa, d) / T
        lower = sink_lower(T, kappa, d) / T
        ax.fill_between(T, lower, upper, color=BLUE, alpha=0.09)
        ax.plot(T, upper, color=BLUE, label="Sink upper bound")
        ax.plot(T, lower, color=BLUE, linestyle="--", label="Sink lower bound")
        ax.plot(T, diag_qk_lower(T, kappa, d) / T, color=ORANGE, linestyle="-.",
                label="Diagonal QK lower bound")
        ax.set_xscale("log")
        ax.set_xlim(3, 1000)
        ax.set_ylim(0, 15)
        ax.set_yticks([0, 5, 10, 15])
        ax.grid(alpha=0.18)
        ax.set_xlabel("Sequence length $T$")
        ax.set_ylabel("Cost bound / $T$")
        ax.set_title(r"(a) Full cost: $\kappa=4$, $d=T+4$")
        ax.legend(loc="upper right", fontsize=6.5, handlelength=1.8, labelspacing=0.2,
                  borderaxespad=0.2)

        ax = axes_pt(fig, 38.578365, 29.765865, 185.921395, 62.077645)
        delta = np.linspace(0, 0.999, 501)
        styles = [(0.0, BLUE, "-"), (0.1, ORANGE, "--"), (0.3, GREEN, "-.")]
        for eta, color, linestyle in styles:
            ax.plot(delta, gram_bound(delta, eta), color=color, linestyle=linestyle,
                    label=rf"$\eta={eta:g}$")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.75)
        ax.set_yticks([0, 0.25, 0.5, 0.75])
        ax.grid(alpha=0.18)
        ax.set_xlabel(r"Gram perturbation bound $\delta$")
        ax.set_ylabel(r"$C_{\mathrm{MLP}}/(T-1)$ bound")
        ax.set_title("(b) Geometry and output error")
        ax.legend(loc="upper right", fontsize=7, labelspacing=0.2)

        save(fig, outdir, "fig2_bounds.pdf")


# Figure 3: regular-polygon positions

def figure3(outdir):
    kappa, d = 1.0, 6
    n = 12
    theta = 2 * np.pi / n

    def vertex(t, radius=1.0):
        return radius * np.array([np.cos(t * theta), np.sin(t * theta)])

    with plt.rc_context(SERIF_STYLE):
        fig = new_figure(486.0, 158.4)

        # (a) positions on a regular 12-gon and the required copy routing
        ax = axes_pt(fig, 6.8839119466, 31.00024, 119.754484, 111.39952)
        ax.set_xlim(-1.43, 1.58)
        ax.set_ylim(-1.4, 1.4)
        ax.axis("off")
        ring = np.array([vertex(t) for t in range(1, n + 2)])
        ax.plot(ring[:, 0], ring[:, 1], color="#aaaaaa", linewidth=0.9)
        ax.scatter(ring[:-1, 0], ring[:-1, 1], s=12, color=BLUE, linewidths=1.0, zorder=3)
        for t in range(2, n + 1):  # copy query at t selects key t - 1
            ax.add_patch(FancyArrowPatch(vertex(t, 1.15), vertex(t - 1, 1.15),
                                         connectionstyle="arc3,rad=-0.16", arrowstyle="->",
                                         mutation_scale=6, linewidth=0.7, color=ORANGE))
        angles = np.linspace(-0.7 * np.pi, 1.1 * np.pi, 70)  # first copy selects itself
        loop = vertex(1, 1.22) + 0.16 * np.c_[np.cos(angles), np.sin(angles)]
        ax.add_patch(FancyArrowPatch(path=Path(loop), arrowstyle="->", mutation_scale=6,
                                     linewidth=0.8, color=ORANGE))
        for t in (4, 7, 10):
            ax.annotate(rf"$p_{{{t}}}$", vertex(t, 1.30), ha="center", va="center", fontsize=7)
        ax.text(1.12, 0.84, r"$p_1$: self", ha="center", fontsize=6.7, color=ORANGE)
        ax.text(0, 0, "copy queries\n$t\\geq 2$:\npredecessor", ha="center", va="center",
                fontsize=7, color=ORANGE)
        ax.set_title("(a) Regular 12-gon positions")

        # (b) the second difference at one vertex
        ax = axes_pt(fig, 136.5225478932, 60.4354081397, 130.072264451, 52.5291837206)
        ax.set_xlim(-0.78, 0.78)
        ax.set_ylim(0.52, 1.15)
        ax.axis("off")
        x = np.linspace(-0.73, 0.73, 250)
        ax.plot(x, np.sqrt(1 - x ** 2), color="#aaaaaa", linewidth=0.8)
        left = np.array([-np.sin(theta), np.cos(theta)])   # p_{t+1}
        top = np.array([0.0, 1.0])                         # p_t
        right = np.array([np.sin(theta), np.cos(theta)])   # p_{t-1}
        mid = (left + right) / 2
        ax.plot([left[0], right[0]], [left[1], right[1]], color=GREY, linewidth=0.8,
                linestyle=":")
        ax.scatter(*np.array([left, top, right]).T, s=14, color=BLUE, linewidths=1.0, zorder=3)
        ax.scatter(*mid, s=11, color=GREY, linewidths=1.0, zorder=3)
        ax.add_patch(FancyArrowPatch(top, mid, arrowstyle="->", mutation_scale=7, linewidth=1.0,
                                     color=GREEN))
        for point, label in ((top, "$p_t$"), (left, "$p_{t+1}$"), (right, "$p_{t-1}$")):
            ax.text(point[0], point[1] + 0.045, label, ha="center", fontsize=8)
        ax.text(-0.045, 0.95, r"$\frac{1}{2}\Delta_t$", ha="right", va="center", fontsize=7,
                color=GREEN)
        ax.text(0.025, 0.858, "midpoint", ha="left", va="top", fontsize=6.8, color=GREY)
        ax.text(0, 0.65, r"$1-\cos\theta=\Theta(T^{-2})$", ha="center", fontsize=7, color=GREEN)
        ax.set_title("(b) Small second difference")

        # (c) routing and MLP costs on the polygon
        ax = axes_pt(fig, 304.3452923442, 31.00024, 172.1544676558, 111.39952)
        T = np.arange(5, 1001)
        qk_upper = polygon_qk_construction(T, kappa, d)
        qk_lower = polygon_qk_lower(T, kappa, d)
        mlp_upper = np.full(T.shape, POLYGON_MLP_CONSTRUCTION)
        mlp_lower = np.full(T.shape, POLYGON_MLP_LOWER)
        ax.fill_between(T, qk_lower, qk_upper, color=BLUE, alpha=0.07)
        ax.fill_between(T, mlp_lower, mlp_upper, color=ORANGE, alpha=0.06)
        ax.plot(T, qk_upper, color=BLUE, label="Sink QK construction")
        ax.plot(T, qk_lower, color=BLUE, linestyle="--", label="Copy QK lower bound")
        ax.plot(T, mlp_upper, color=ORANGE, label="Sink MLP construction")
        ax.plot(T, mlp_lower, color=ORANGE, linestyle="--", label="Sink MLP lower bound")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(5, 1000)
        ax.set_ylim(0.75, 5e5)
        ax.grid(alpha=0.15)
        ax.set_xlabel("Sequence length $T$")
        ax.set_ylabel("Cost")
        ax.set_title(r"(c) Costs: $d=6$, $\kappa=1$")
        ax.legend(loc="upper left", fontsize=6.1, handlelength=1.6, labelspacing=0.2,
                  borderaxespad=0.2)

        save(fig, outdir, "fig3_polygon.pdf")


# Figure 4: MLP cost of trained sink blocks

def read_training_results(path):
    """Per-seed results of train_sink_blocks.py, grouped by sequence length."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    lengths = sorted({int(row["T"]) for row in rows})

    def column(name):
        return [np.array([float(row[name]) for row in rows if int(row["T"]) == T])
                for T in lengths]

    return np.array(lengths), column("c_mlp"), column("bound_theorem_3_3")


def figure4(outdir, results):
    T, cost, adjusted = read_training_results(results)
    seeds = len(cost[0])
    mean = np.array([c.mean() for c in cost])
    std = np.array([c.std(ddof=1) for c in cost])
    adjusted = np.array([b.mean() for b in adjusted])    # Theorem 3.3 on each block's own error

    style = dict(SERIF_STYLE)
    style.update({"axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                  "lines.linewidth": 1.5})
    with plt.rc_context(style):
        fig = new_figure(242.4, 174.0)
        ax = axes_pt(fig, 39.2, 33.965627, 196.0, 132.834)
        ax.plot(T, sink_mlp_construction(T), color=BLUE, label="explicit construction")
        ax.errorbar(T, mean, yerr=std, color=ORANGE, marker="o", markersize=3, capsize=2,
                    label=rf"trained (mean$\pm$std, {seeds} seeds)")
        ax.plot(T, (T - 1) / np.sqrt(2), color=BLUE, linestyle="--",
                label=r"lower bound $(T-1)/\sqrt{2}$")
        ax.plot(T, adjusted, color="#777777", linestyle=":", label="error-adjusted bound")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(T, [str(t) for t in T])
        ax.minorticks_off()
        ax.grid(alpha=0.18)
        ax.set_xlabel("Sequence length $T$")
        ax.set_ylabel(r"$C_{\mathrm{MLP}}$")
        ax.legend(loc="lower right", fontsize=6)

        save(fig, outdir, "fig4_trained.pdf")


# Figure 5: the common-shift family of Appendix E

def figure5(outdir):
    T = 16
    blue, red = "#2265a8", "#a34832"
    rho = np.linspace(0, 1, 600, endpoint=False)
    limit = shift_limit(T)

    with plt.rc_context(SANS_STYLE):
        fig = new_figure(510.768, 258.560625)
        ax = axes_pt(fig, 55.7, 40.840625, 447.868, 210.52)
        ax.plot(rho, shift_ratio(rho, T), color=blue, linewidth=2.5,
                label=r"Exact family: $u=-\rho p_1$")
        ax.axhline(2.0, color=red, linewidth=1.7, linestyle="--", label="Uniform upper bound: $2$")
        ax.plot([1.0], [limit], marker="o", markersize=7, markerfacecolor="white",
                markeredgecolor=blue, markeredgewidth=2.0, linestyle="none", zorder=5)
        ax.annotate(rf"$L_{{{T}}}\approx {limit:.6f}$" + "\n(one-sided limit)", (1.0, limit),
                    xytext=(0.53, 1.77), ha="left", fontsize=10, color=blue,
                    arrowprops=dict(arrowstyle="->", color=blue, linewidth=1.1))
        ax.set_xlim(0, 1.025)
        ax.set_ylim(0.93, 2.07)
        ax.set_yticks([1.0, 1.25, 1.5, 1.75, 2.0])
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel(r"Shift magnitude $\rho$  $(0\leq\rho<1)$")
        ax.set_ylabel(r"$\|YH\|_{\mathrm{op}}/\|P\|_{\mathrm{op}}$")
        ax.legend(loc="upper left", fontsize=9.5, bbox_to_anchor=(0.01, 0.88))

        save(fig, outdir, "fig5_shift_family.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--outdir", default="figures")
    parser.add_argument("--results", default="results/trained_sink_blocks.csv",
                        help="per-seed results of train_sink_blocks.py (Figure 4)")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    figure1(args.outdir)
    figure2(args.outdir)
    figure3(args.outdir)
    figure4(args.outdir, args.results)
    figure5(args.outdir)


if __name__ == "__main__":
    main()
