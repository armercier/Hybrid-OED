"""Paper figure F11: how points are placed, and what each case of Fig. 7 holds equal (drawn from real runs, 4 shots).

Optional extended version (--show-layouts), top: (a) moving array (case (i)), adaptive moves (ad_j30a): 30 sensors measured at five successive positions, each step
along the design direction on the current model; random moves use the same step lengths in random directions (Fig. 9).
(b) Batches of ten (cases (ii), (iii)), adaptive points (a30): batch 1 measured as laid out, batches 2-3 moved by the
design (arrow: from the planned to the measured position) on the model inverted from the batches before.
Grey circles: the five features (for orientation only; no strategy uses them).
Bottom (c): protocol of each scenario, adaptive run vs its static baseline (names and labels revised 15 Dec, user). Block widths are proportional to the cost: M = points
measured, I = inversion updates; D = design step. Right: points measured and inversion updates in total.
Changed 27 Nov (user): the random-move panel is replaced by the case timelines.

Usage:  python src/ldv_pmma/plot_strategies.py
Output: reports/2026-11_mssp_paper/figures/F11_strategies.{pdf,png}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from paper_style import ADAPTIVE, CAT, GRID, INK, MUTED, RANDOM, apply

REPO = Path(__file__).resolve().parents[2]
INV = REPO / "ldv_pmma_results" / "inversion"
PREP = REPO / "ldv_work" / "prepared"
OUT = REPO / "reports" / "2026-11_mssp_paper" / "figures"
BATCH = [CAT[0], CAT[7], CAT[5]]          # batch 1 near-black, 2 deep blue, 3 mid blue


def traj(tag):
    return json.loads((INV / tag / "settings.json").read_text())["trajectory"]


def frame(ax, R, O, geo):
    lo, hi = R.min(0) - O, R.max(0) - O
    ax.add_patch(Rectangle(lo, *(hi - lo), fill=False, ec=MUTED, lw=0.8, ls="--"))
    for d in geo.values():
        ax.add_patch(Circle((d["x"] - O[0], d["y"] - O[1]), 6, fc="none", ec=GRID, lw=1.6, zorder=1))
    ax.set_xlim(lo[0] - 8, hi[0] + 8); ax.set_ylim(lo[1] - 8, hi[1] + 8)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


WM, WI, WD, GAP = 0.05, 0.03, 0.36, 0.07     # width per measured point, per inversion update, of a design step


def blocks(ax, y, steps, h=0.62):
    """Draw one protocol row at height y; steps: (kind, n) with kind M (n points), I (n updates), D, P (one-pass
    re-inversion of all points, n updates) or T (text). Returns the right end."""
    col = {"M": "#a7cef1", "I": "#c4c4c4", "P": "#c4c4c4", "D": "#f8bc79"}
    x = 0.0
    for k, n in steps:
        if k == "T":
            ax.text(x + 0.02, y, n, ha="left", va="center", fontsize=8, color=INK)
            x += 0.75
            continue
        w = {"M": WM * (n or 0), "I": WI * (n or 0), "P": WI * (n or 0), "D": WD}[k]
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=col[k],
                                    ec=INK if k == "P" else "none", lw=0.6, ls=(0, (2, 1.5))))
        lab = {"M": f"M{n}", "I": f"I{n}", "P": f"I{n}, all 30 points", "D": "D"}[k]
        ax.text(x + w / 2, y, lab, ha="center", va="center", fontsize=7, color="black")
        x += w + GAP
    return x


def cases(ax):
    """(c): the three cases, designed run vs baseline, with totals."""
    mv = [("M", 30), ("I", 20)] + [("D", None), ("M", 30), ("I", 20)] * 4
    bt = [("M", 10), ("I", 33), ("D", None), ("M", 10), ("I", 33), ("D", None), ("M", 10), ("I", 34)]
    st = [("M", 30), ("I", 100)]
    sts = [("M", 10), ("I", 33), ("M", 10), ("I", 33), ("M", 10), ("I", 34)]
    rows = [("(i) Fixed receiver budget", (mv, "\u2248145", "100"), (st, "30", "100"), (True, False)),
            ("(ii) Fixed acquisition budget", (bt + [("T", "then"), ("P", 100)], "30", "200"), (st, "30", "100"),
             (False, True)),
            ("(iii) Fixed acquisition and inversion budgets", (bt, "30", "100"), (sts, "30", "100"), (False, False))]
    y = 0.0
    XT = 15.6                                    # totals column
    for title, des, base, bold in rows:
        ax.text(-2.3, y, title, ha="left", va="center", fontsize=9, color=INK, fontweight="bold")
        for r, (steps, pts, upd) in enumerate((des, base)):
            yy = y - 0.85 - 0.8 * r
            ax.text(-0.12, yy, ("Adaptive", "Static")[r], ha="right", va="center", fontsize=8, color="black")
            blocks(ax, yy, steps)
            ax.text(XT, yy, pts, ha="right", va="center", fontsize=8, color="black", fontweight="bold" if r == 0 and bold[0] else "normal")
            ax.text(XT + 2.3, yy, upd, ha="right", va="center", fontsize=8, color="black",
                    fontweight="bold" if r == 0 and bold[1] else "normal")
        y -= 2.75
    ax.text(XT, 0.0, "Distinct scan points", ha="right", va="center", fontsize=8, color="black")
    ax.text(XT + 2.3, 0.0, "FWI updates", ha="right", va="center", fontsize=8, color="black")
    ax.text(-2.3, y + 0.45, "M: measurement (width \u221d scan points)    I: FWI updates (width \u221d updates)    "
            "D: update receiver positions", ha="left", va="center", fontsize=8, color="black")
    ax.set_xlim(-2.4, XT + 2.4); ax.set_ylim(y + 0.1, 0.45); ax.axis("off")


def extended_figure():
    R = np.load(PREP / "scatter.npz")["R"]
    O = 0.5 * (R.min(0) + R.max(0))
    geo = json.loads((PREP / "geometry.json").read_text())["scatter"]["defects"]
    fig = plt.figure(figsize=(8.6, 6.0))
    # (a) moving array, adaptive moves
    ax = fig.add_axes([0.01, 0.585, 0.475, 0.36]); frame(ax, R, O, geo)
    P = np.stack([R[t["measured_idx"]] - O for t in traj("ad_j30a")])      # rounds x sensors x 2
    for s in range(P.shape[1]):
        ax.plot(P[:, s, 0], P[:, s, 1], "-", color=ADAPTIVE, lw=0.9, alpha=0.85, zorder=2)
    ax.plot(P[0, :, 0], P[0, :, 1], "o", ms=3.2, mfc="white", mec=ADAPTIVE, mew=0.7, zorder=3, label="Initial positions")
    ax.plot(P[-1, :, 0], P[-1, :, 1], "o", ms=4, color=ADAPTIVE, mec="white", mew=0.4, zorder=4, label="Final positions")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=6.5, handletextpad=0.2,
              columnspacing=0.8)
    ax.set_title("(a) Moving array, scenario (i): 30 receivers, 5 acquisition rounds", fontsize=8, loc="left")
    ax.plot([-140, -90], [-112, -112], "-", color=INK, lw=1.2, clip_on=False)
    ax.text(-115, -110, "50 mm", ha="center", va="bottom", fontsize=6)
    # (b) batches of ten, adaptive points
    ax = fig.add_axes([0.515, 0.585, 0.475, 0.36]); frame(ax, R, O, geo)
    for k, t in enumerate(traj("a30")):
        meas = R[t["measured_idx"]] - O
        if k > 0:
            st = np.array(t["start_mm"]) - O
            for p, q in zip(st, meas):
                ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=BATCH[k], lw=0.8, mutation_scale=6,
                                                      shrinkA=0, shrinkB=2.5), zorder=2)
            ax.plot(*st.T, "o", ms=3.2, mfc="white", mec=BATCH[k], mew=0.7, zorder=3)
        ax.plot(*meas.T, "o", ms=4, color=BATCH[k], mec="white", mew=0.4, zorder=4)
    hb = [Line2D([], [], marker="o", ls="", ms=4, color=BATCH[k], mec="white", mew=0.4, label=f"Batch {k + 1}")
          for k in range(3)]
    hb += [Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec=MUTED, mew=0.7, label="Planned position"),
           Line2D([], [], marker="o", ls="", ms=4, color=MUTED, mec="white", mew=0.4, label="Measured position"),
           Line2D([], [], ls="-", color=MUTED, lw=0.8, marker=">", markevery=[1], ms=3,
                  label="Design displacement (planned \u2192 measured)")]
    ax.legend(handles=hb, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=6.5,
              handletextpad=0.3, columnspacing=0.8)
    ax.set_title("(b) Sequential acquisition, scenarios (ii) and (iii): 3 batches of 10 points", fontsize=8, loc="left")
    # (c) the three cases
    ax = fig.add_axes([0.01, 0.0, 0.98, 0.5])
    cases(ax)
    ax.set_title("(c) Operational scenarios and computational budgets", fontsize=8, loc="left")
    return fig


def main():
    apply()
    if "--show-layouts" in sys.argv:
        fig = extended_figure()
    else:
        fig = plt.figure(figsize=(8.6, 2.9))
        cases(fig.add_axes([0.01, 0.02, 0.98, 0.96]))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"F11_strategies.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.04)
    print(OUT / "F11_strategies.png")


if __name__ == "__main__":
    main()
