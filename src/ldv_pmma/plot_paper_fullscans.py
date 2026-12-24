"""Full-scan thickness maps with feature outlines and the 8 mm detection radius.

Usage:  python src/ldv_pmma/plot_paper_fullscans.py
Output: reports/2026-11_mssp_paper/figures/F7_fullscans.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle, Rectangle

from score_inversions import PREP, thickness

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "reports" / "2026-11_mssp_paper" / "figures"
from paper_style import THICK_CMAP, INK, apply
RUNS = [("v3", "(a) Four source configurations"), ("s2full", "(b) Two source configurations"), ("k1full", "(c) One source configuration")]


def main():
    geo = json.loads((PREP / "geometry.json").read_text())
    R = np.load(PREP / "scatter.npz")["R"]
    O = 0.5 * (R.min(0) + R.max(0))
    D = {n: (d, d["x"] - O[0], d["y"] - O[1]) for n, d in geo["scatter"]["defects"].items()}
    apply()
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True, gridspec_kw=dict(wspace=0.06))
    norm = TwoSlopeNorm(vmin=4.0, vcenter=10.0, vmax=16.0)
    for ax, (tag, title) in zip(axs, RUNS):
        h, Xc, Yc, st = thickness(tag)
        X, Y = Xc * 1e3 - O[0], Yc * 1e3 - O[1]
        sp = X[1, 0] - X[0, 0]
        im = ax.imshow(np.clip(h, 4, 16).T, origin="lower", cmap=THICK_CMAP, norm=norm, aspect="equal",
                       extent=(X[0, 0] - sp / 2, X[-1, 0] + sp / 2, Y[0, 0] - sp / 2, Y[0, -1] + sp / 2))
        for n, (d, x, y) in D.items():
            p = Circle((x, y), d["diameter_mm"] / 2) if n.startswith("D") else Rectangle((x - 5, y - 5), 10, 10)
            p.set(fill=False, ec="#111111", lw=1.0, zorder=5); ax.add_patch(p)
            ax.add_patch(Circle((x, y), 8, fill=False, ec=INK, lw=0.6, ls=":", zorder=5))
            if tag == "v3":
                ax.text(x + 14, y + 14, n, fontsize=8, color=INK, zorder=6, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.8))
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.set_xlim(R[:, 0].min() - O[0] - 3, R[:, 0].max() - O[0] + 3)
        ax.set_ylim(R[:, 1].min() - O[1] - 3, R[:, 1].max() - O[1] + 3)
        ax.set_xticks([-100, -50, 0, 50, 100]); ax.tick_params(labelsize=8, colors=INK)
        ax.set_xlabel("x (mm)")
    axs[0].set_ylabel("y (mm)")
    cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01, extend="both")
    cb.set_label("thickness h (mm)")
    # line-style legend is in the paper caption (26 Nov)
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"F7_fullscans.{ext}", dpi=200, bbox_inches="tight")
    print(OUT / "F7_fullscans.png")


if __name__ == "__main__":
    main()
