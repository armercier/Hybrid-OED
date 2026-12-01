"""Draft (29 Nov, supervisor): Figs. 7 and 8 as vertical bar charts with absolute values instead of gains.

Bars: mean over the nine runs of each strategy (3 start layouts rc30, j30a, j30b x 4, 2, 1 shots), grouped by case; each
case shows its own baseline (static | one-pass for (i) and (ii), static | staged for (iii)). Dots: the individual runs,
marker = shot setting, stacked when equal. Same runs and pairs as F10a / F10c (BAL rows of plot_funnel).
Panels: (a) features found at a 1 % false-indication rate (of 5; numbers above the bars: maps with all five found);
(b) false indications at the 2 mm threshold (3 mm until 1 Dec): false calls, i.e. connected regions of a > 2 mm touching no 20 mm feature
zone (plot_precision.pr_scores); (c) RMS difference to the 4-shot full scan (mm). Variant "pr": recall and precision.

Usage:  python src/ldv_pmma/plot_bars.py     (run plot_precision.py first: reads scores_pr.json)
Output: reports/2026-11_mssp_paper/figures/F10d_bars.{pdf,png}
"""
from __future__ import annotations

import json

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_style import CAT, GRID, INK, apply
from plot_funnel import BAL, OUT, SH_COL, SH_MK, SHOTS, STARTS, done, scores
from score_inversions import INV, PREP

BASE, ADA, PRE, RND = "#d9d9d9", CAT[4], CAT[2], "#8c8c8c"
# (case label, [(bar label, BAL row, which of the pair: 0 designed / 1 baseline, colour)])
GROUPS = [("(i) equal inversion cost,\nmore scan time", [("static |\none-pass", 0, 1, BASE), ("adaptive |\nstaged", 0, 0, ADA),
                                                          ("pre-planned |\nstaged", 1, 0, PRE), ("random |\nstaged", 2, 0, RND)]),
          ("(ii) equal scan time,\nmore inversion cost", [("static |\none-pass", 3, 1, BASE), ("adaptive |\none-pass", 3, 0, ADA),
                                                          ("pre-planned |\none-pass", 4, 0, PRE)]),
          ("(iii) equal scan time\nand inversion cost", [("static |\nstaged", 5, 1, BASE), ("adaptive |\nstaged", 5, 0, ADA)])]


def main():
    apply()
    geo = json.loads((PREP / "geometry.json").read_text())["scatter"]["defects"]
    R = np.load(PREP / "scatter.npz")["R"]
    O = 0.5 * (R.min(0) + R.max(0))
    P = json.loads((INV / "scores_pr.json").read_text())
    S3 = json.loads((INV / "scores_v3.json").read_text())
    cache = {}
    METRICS = [("features found (of 5)\n1 % false-indication rate", lambda t: scores([t], cache, geo, O)[0, 0], (0, 5.6)),
               ("false indications\n(false calls, 2 mm threshold)", lambda t: P[t]["false"], (0, 7.8)),
               ("RMS to full scan (mm)", lambda t: P[t]["rms"], None)]
    import sys
    name = "F10d_bars"
    if "pr" in sys.argv[1:]:                                # variant: recall and precision (2 mm threshold) only
        METRICS = [("recall (of 5 features)\n2 mm threshold", lambda t: 5 * P[t]["recall"], (0, 5.6)),
                   ("precision\nfound / (found + false calls)", lambda t: P[t]["precision"], (0, 1.12))]
        name = "F10d_bars_pr"
    fig, axs = plt.subplots(len(METRICS), 1, figsize=(8.6, 2.4 * len(METRICS) + 0.6), sharex=True, layout="constrained")
    x, xt, xl, centres = 0.0, [], [], []
    pos = []
    for gi, (case, bars) in enumerate(GROUPS):
        xs = []
        for lab, r, w, col in bars:
            pos.append((x, r, w, col)); xt.append(x); xl.append(lab); xs.append(x); x += 1.0
        centres.append((np.mean(xs), case, xs[0] - 0.5, xs[-1] + 0.5))
        x += 0.7
    for pi, (ax, (ylab, f, ylim)) in enumerate(zip(axs, METRICS)):
        for g, (c, case, a, b) in enumerate(centres):
            if g % 2 == 0:
                ax.axvspan(a - 0.1, b + 0.1, color="#f4f4f4", zorder=0, lw=0)
        for xb, r, w, col in pos:
            runs = [(k, BAL[r](k, s)[w]) for k in SHOTS for s in STARTS if all(done(t) for t in BAL[r](k, s))]
            v = np.array([f(t) for _, t in runs], float)
            ks = [k for k, _ in runs]
            fc = matplotlib.colors.to_rgba(col, 1.0 if col == BASE else 0.28)
            ax.bar(xb, v.mean(), 0.72, color=fc, edgecolor=INK if col == BASE else col, lw=1.4, zorder=2)
            ax.plot([xb - 0.36, xb + 0.36], [v.mean()] * 2, color=INK if col == BASE else col, lw=2.2, zorder=2.5)
            fmt = "{:.2f}" if "RMS" in ylab or "precision" in ylab else "{:.0f}" if "cells" in ylab else "{:.1f}"
            low = ylab.startswith("false indications")
            ax.text(xb, v.mean() + 0.15 if low else 0.02, fmt.format(v.mean()),
                    transform=ax.transData if low else ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7.5, color=INK, fontweight="bold", zorder=4)
            # dots: discrete metrics stacked side by side, continuous ones spread by shot setting
            for k in SHOTS:
                vk = v[[i for i, kk in enumerate(ks) if kk == k]]
                dx = {4: -0.2, 2: 0.0, 1: 0.2}[k]
                if ylim is not None and (vk > ylim[1]).any():        # off-scale runs: value at the top edge, kept in the mean
                    for val in vk[vk > ylim[1]]:
                        ax.text(xb + dx, ylim[1] * 0.985, f"{val:.0f} ↑", ha="center", va="top", fontsize=6.5, color=SH_COL[k])
                    vk = vk[vk <= ylim[1]]
                ax.plot(xb + dx + np.linspace(-0.05, 0.05, len(vk)), vk, SH_MK[k], ms=3.8, mfc="white", mec=SH_COL[k],
                        mew=1.0, zorder=3, ls="")
            if "of 5" in ylab:
                ax.text(xb, 5.25, f"all 5: {int((v == 5).sum())}/{len(v)}", ha="center", fontsize=6.5, color=INK)
        ax.set_ylabel(ylab, fontsize=8)
        ax.text(0.004, 0.985, f"({'abc'[pi]})", transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold", zorder=5)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        if ylim:
            ax.set_ylim(*ylim)
            if "of 5" in ylab:
                ax.set_yticks(range(6))
    axs[-1].set_xticks(xt, xl, fontsize=7)
    axs[-1].set_xlim(-0.6, x - 0.7 - 0.4)
    for c, case, a, b in centres:
        axs[0].text(c, 1.03, case, transform=axs[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    h = [plt.Line2D([], [], ls="", marker=SH_MK[k], ms=4.5, mfc="white", mec=SH_COL[k], mew=1.0,
                    label=f"run, {k} shot{'s' if k > 1 else ''}") for k in SHOTS]
    h.insert(0, plt.Rectangle((0, 0), 1, 1, color="#bfbfbf", label="bar: mean of 9 runs"))
    fig.legend(handles=h, loc="outside lower center", ncol=4, frameon=False, fontsize=7.5)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    print(OUT / f"{name}.png")


if __name__ == "__main__":
    main()
