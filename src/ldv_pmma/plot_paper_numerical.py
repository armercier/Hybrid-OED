"""Paper figure F2: numerical study (2-D acoustic, workshop setting, 10 seeds), paired improvement of the final model
MSE over the fixed receiver layout for the three design objectives (f; dots = seeds, diamond = mean +- sample SD) and
against the total runtime of each run on the GPU (g).
Data: remat_results/multiseed_gpu/scientific/results_per_run.csv (GPU + rematerialisation rerun of the workshop seeds,
RTX 2080 Ti, runtimes include JAX compilation; improvements equal the workshop CPU runs to 0.3 %, see src/remat/README.md).
Changed 26 Nov from the workshop CPU file (oed_multiseed_full_autodiff_results/scientific/results_per_run.csv). Colours: osloS (paper_style); objectives also differ by marker.

Usage:  python src/ldv_pmma/plot_paper_numerical.py
Output: reports/2026-11_mssp_paper/figures/F2_numerical.{pdf,png}
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from paper_style import ADAPTIVE, CAT, GRID, INK, apply

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "remat_results" / "multiseed_gpu" / "scientific" / "results_per_run.csv"
OUT = REPO / "reports" / "2026-11_mssp_paper" / "figures"
METHODS = [("illumination", "Stochastic\nillumination", ADAPTIVE, "o"),
           ("waveform_misfit", "Waveform\nmisfit", CAT[5], "s"),
           ("oracle", "Oracle\n(true model)", CAT[0], "D")]


def main():
    rows = list(csv.DictReader(CSV.open()))
    apply()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0), layout="constrained", gridspec_kw=dict(width_ratios=[1.1, 1]))
    rng = np.random.default_rng(0)
    for i, (key, lab, col, mk) in enumerate(METHODS):
        v = np.array([float(r["improvement_percent"]) for r in rows if r["method"] == key])
        # Rasterise only the seed markers so they remain visible in PDF renderers.
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)) - 0.12, v, s=22, marker=mk, color=col, alpha=0.8,
                   edgecolors="white", linewidths=0.5, zorder=3, rasterized=True)
        ax.errorbar(i + 0.18, v.mean(), yerr=v.std(ddof=1), fmt="D", ms=6, color=col, mec=INK, mew=0.7, capsize=4, lw=1.4, zorder=4)
        ax.annotate(f"{v.mean():.1f} %", (i + 0.3, v.mean()), fontsize=7.5, va="center", color=INK)
    ax.axhline(0, color=INK, lw=0.8, ls="--")
    ax.set_xticks(range(len(METHODS)), [m[1] for m in METHODS], fontsize=8)
    ax.set_xlim(-0.5, len(METHODS) - 0.2)
    ax.set_ylabel("MSE improvement over\nfixed layout (%)")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title("(f) paired improvement, 10 seeds", fontsize=9, loc="left")
    legend_handles = []
    for key, lab, col, mk in METHODS:
        sel = [r for r in rows if r["method"] == key]
        ax2.scatter([float(r["runtime_total_seconds"]) for r in sel], [float(r["improvement_percent"]) for r in sel],
                    s=22, marker=mk, color=col, alpha=0.85, edgecolors="white", linewidths=0.5, rasterized=True)
        legend_handles.append(Line2D([], [], linestyle="none", marker=mk, markersize=np.sqrt(22),
                                     color=col, alpha=0.85, markeredgecolor="white", markeredgewidth=0.5,
                                     label=lab.replace("\n", " ")))
    base = [float(r["runtime_total_seconds"]) for r in rows if r["method"] == "baseline"]
    ax2.axvline(np.mean(base), color=INK, lw=0.8, ls=":")
    ax2.annotate("fixed layout", (np.mean(base), 31), xytext=(3, 0), textcoords="offset points", fontsize=7.5, color=INK, va="top")
    ax2.axhline(0, color=INK, lw=0.8, ls="--")
    ax2.set_xlabel("total runtime per run, GPU (s)"); ax2.set_ylabel("MSE improvement (%)")
    ax2.grid(color=GRID, lw=0.6); ax2.set_axisbelow(True)
    legend = ax2.legend(handles=legend_handles, frameon=False, fontsize=7.5, loc="center left",
                        bbox_to_anchor=(0.1, 0.55))
    legend.set_rasterized(True)
    ax2.set_title("(g) runtime vs improvement", fontsize=9, loc="left")
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"F2_numerical.{ext}", dpi=300 if ext == "pdf" else 200)
    print(OUT / "F2_numerical.png")


if __name__ == "__main__":
    main()
