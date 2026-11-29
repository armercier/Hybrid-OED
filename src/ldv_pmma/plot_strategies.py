"""Paper figure F11: how points are placed, and what each case of Fig. 7 holds equal (drawn from real runs, 4 shots).

Top: (a) moving array (case (i)), adaptive moves (ad_j30a): 30 sensors measured at five successive positions, each step
along the design direction on the current model; random moves use the same step lengths in random directions (Fig. 9).
(b) Batches of ten (cases (ii), (iii)), adaptive points (a30): batch 1 measured as laid out, batches 2-3 moved by the
design (arrow: from the planned to the measured position) on the model inverted from the batches before.
Grey circles: the five features (for orientation only; no strategy uses them).
Bottom (c): protocol of each case, designed run vs its baseline. Block widths are proportional to the cost: M = points
measured, I = inversion updates; D = design step. Right: points measured and inversion updates in total.
Changed 27 Nov (user): the random-move panel is replaced by the case timelines.

Usage:  python src/ldv_pmma/plot_strategies.py
Output: reports/2026-11_mssp_paper/figures/F11_strategies.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    col = {"M": CAT[0], "I": "#c4c4c4", "P": "#c4c4c4", "D": ADAPTIVE}
    x = 0.0
    for k, n in steps:
        if k == "T":
            ax.text(x + 0.02, y, n, ha="left", va="center", fontsize=6.5, color=INK)
            x += 0.75
            continue
        w = {"M": WM * (n or 0), "I": WI * (n or 0), "P": WI * (n or 0), "D": WD}[k]
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=col[k],
                                    ec=INK if k == "P" else "none", lw=0.6, ls=(0, (2, 1.5))))
        lab = {"M": f"M{n}", "I": f"I{n}", "P": f"I{n}, all 30 points", "D": "D"}[k]
        ax.text(x + w / 2, y, lab, ha="center", va="center", fontsize=6, color="white" if k in "MD" else INK)
        x += w + GAP
    return x


def cases(ax):
    """(c): the three cases, designed run vs baseline, with totals."""
    mv = [("M", 30), ("I", 20)] + [("D", None), ("M", 30), ("I", 20)] * 4
    bt = [("M", 10), ("I", 33), ("D", None), ("M", 10), ("I", 33), ("D", None), ("M", 10), ("I", 34)]
    st = [("M", 30), ("I", 100)]
    sts = [("M", 10), ("I", 33), ("M", 10), ("I", 33), ("M", 10), ("I", 34)]
    rows = [("(i) equal inversion cost, more scan time", (mv, "145", "100"), (st, "30", "100"), (True, False)),
            ("(ii) equal scan time, more inversion cost", (bt + [("T", "then"), ("P", 100)], "30", "200"), (st, "30", "100"),
             (False, True)),
            ("(iii) equal scan time and inversion cost", (bt, "30", "100"), (sts, "30", "100"), (False, False))]
    y = 0.0
    XT = 15.6                                    # totals column
    for title, des, base, bold in rows:
        ax.text(-2.3, y, title, ha="left", va="center", fontsize=7.5, color=INK, fontweight="bold")
        for r, (steps, pts, upd) in enumerate((des, base)):
            yy = y - 0.85 - 0.8 * r
            ax.text(-0.12, yy, ("designed", "baseline")[r], ha="right", va="center", fontsize=6.5, color=MUTED)
            blocks(ax, yy, steps)
            ax.text(XT, yy, pts, ha="right", va="center", fontsize=7, color=INK, fontweight="bold" if r == 0 and bold[0] else "normal")
            ax.text(XT + 2.3, yy, upd, ha="right", va="center", fontsize=7, color=INK,
                    fontweight="bold" if r == 0 and bold[1] else "normal")
        y -= 2.75
    ax.text(XT, 0.0, "points measured", ha="right", va="center", fontsize=6.5, color=MUTED)
    ax.text(XT + 2.3, 0.0, "inversion updates", ha="right", va="center", fontsize=6.5, color=MUTED)
    ax.text(-2.3, y + 0.45, "M: measure (width \u221d points measured)    I: inversion updates (width \u221d updates)    "
            "D: design step", ha="left", va="center", fontsize=6.5, color=MUTED)
    ax.text(-2.3, y - 0.15, "Variants of the designed run: pre-planned = D computed before the scan on the background model; "
            "random = D replaced by a random step of the same length", ha="left", va="center", fontsize=6.5, color=MUTED)
    ax.set_xlim(-2.4, XT + 2.4); ax.set_ylim(y - 0.45, 0.45); ax.axis("off")


def main():
    apply()
    R = np.load(PREP / "scatter.npz")["R"]
    O = 0.5 * (R.min(0) + R.max(0))
    geo = json.loads((PREP / "geometry.json").read_text())["scatter"]["defects"]
    fig = plt.figure(figsize=(8.6, 6.0))
    # (a) moving array, adaptive moves
    ax = fig.add_axes([0.01, 0.585, 0.475, 0.36]); frame(ax, R, O, geo)
    P = np.stack([R[t["measured_idx"]] - O for t in traj("ad_j30a")])      # rounds x sensors x 2
    for s in range(P.shape[1]):
        ax.plot(P[:, s, 0], P[:, s, 1], "-", color=ADAPTIVE, lw=0.9, alpha=0.85, zorder=2)
    ax.plot(P[0, :, 0], P[0, :, 1], "o", ms=3.2, mfc="white", mec=ADAPTIVE, mew=0.7, zorder=3, label="start")
    ax.plot(P[-1, :, 0], P[-1, :, 1], "o", ms=4, color=ADAPTIVE, mec="white", mew=0.4, zorder=4, label="position 5")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=6.5, handletextpad=0.2,
              columnspacing=0.8)
    ax.set_title("(a) moving array, case (i): 30 sensors, 5 positions", fontsize=8, loc="left")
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
        ax.plot(*meas.T, "o", ms=4, color=BATCH[k], mec="white", mew=0.4, zorder=4, label=f"batch {k + 1}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=6.5, handletextpad=0.2,
              columnspacing=0.8)
    ax.set_title("(b) batches of ten, cases (ii), (iii): 30 points", fontsize=8, loc="left")
    # (c) the three cases
    ax = fig.add_axes([0.01, 0.0, 0.98, 0.5])
    cases(ax)
    ax.set_title("(c) what each case holds equal: designed run vs baseline", fontsize=8, loc="left")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"F11_strategies.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.04)
    print(OUT / "F11_strategies.png")


if __name__ == "__main__":
    main()
