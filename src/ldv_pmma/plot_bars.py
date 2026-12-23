"""Draft (29 Nov, supervisor): Figs. 7 and 8 as vertical bar charts with absolute values instead of gains.

Bars: mean over the nine runs of each strategy (3 start layouts rc30, j30a, j30b x 4, 2, 1 shots), grouped by case; each
case shows its own baseline (static | one-pass for (i) and (ii), static | staged for (iii)). Dots: the individual runs,
marker = shot setting, stacked when equal. Same runs and pairs as F10a / F10c (BAL rows of plot_funnel).
Panels: (a) features found at a 1 % false-indication rate (out of 5; numbers above the bars: runs with all five detected);
(b) false indications at the 2 mm threshold (3 mm until 1 Dec): false calls, i.e. connected regions of a > 2 mm touching no 20 mm feature
zone (plot_precision.pr_scores); (c) RMS difference to the 4-shot full scan (mm). Variant "pr": recall (fraction of the 5 features) and precision.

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
# scenario names and sentence case as in Fig. 6 (15 Dec, user)
# bar labels: placement only (inversion protocols are in Fig. 6 and Sec. 7.1)
GROUPS = [("(i) Fixed receiver\nbudget", [("Static", 0, 1, BASE), ("Adaptive", 0, 0, ADA),
                                        ("Pre-planned", 1, 0, PRE), ("Random", 2, 0, RND)]),
          ("(ii) Fixed acquisition\nbudget", [("Static", 3, 1, BASE), ("Adaptive", 3, 0, ADA), ("Pre-planned", 4, 0, PRE)]),
          ("(iii) Fixed acquisition\nand inversion budgets", [("Static", 5, 1, BASE), ("Adaptive", 5, 0, ADA),
                                                          ("Pre-planned", 6, 0, PRE)])]
FW, LM, RM, PH, GAP, TOP, BOT = 8.6, 0.78, 0.1, 2.15, 0.14, 0.72, 0.62   # inches: identical x geometry in both figures


def main():
    apply()
    geo = json.loads((PREP / "geometry.json").read_text())["scatter"]["defects"]
    R = np.load(PREP / "scatter.npz")["R"]
    O = 0.5 * (R.min(0) + R.max(0))
    P = json.loads((INV / "scores_pr.json").read_text())
    S3 = json.loads((INV / "scores_v3.json").read_text())
    cache = {}
    METRICS = [("Features detected (out of 5)\n1 % false-indication rate", lambda t: scores([t], cache, geo, O)[0, 0], (0, 6.2)),
               ("False calls\n(2 mm threshold)", lambda t: P[t]["false"], (0, 7.8)),
               ("RMS difference from the\nfull-scan thickness map (mm)", lambda t: P[t]["rms"], None)]
    import sys
    name = "F10d_bars"
    if "pr" in sys.argv[1:]:                                # variant: recall and precision (2 mm threshold) only
        METRICS = [("Recall\nfound / 5 features (2 mm threshold)", lambda t: P[t]["recall"], (0, 1.24)),
                   ("Precision\nfound / (found + false calls)", lambda t: P[t]["precision"], (0, 1.24))]
        name = "F10d_bars_pr"
    n = len(METRICS)
    FH = TOP + BOT + n * PH + (n - 1) * GAP
    fig = plt.figure(figsize=(FW, FH))
    axs = []
    for i in range(n):
        y0 = FH - TOP - (i + 1) * PH - i * GAP
        axs.append(fig.add_axes([LM / FW, y0 / FH, 1 - (LM + RM) / FW, PH / FH], sharex=axs[0] if axs else None))
    for ax in axs[:-1]:
        ax.tick_params(labelbottom=False)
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
            fmt = "{:.2f}" if "RMS" in ylab or ylab.startswith(("Precision", "Recall")) else "{:.0f}" if "cells" in ylab else "{:.1f}"
            low = ylab.startswith("False calls")
            yl = v.mean() + 0.12
            if low:                                              # lift the label above any run marker it would touch
                for val in sorted(v[v <= (ylim[1] if ylim else np.inf)]):
                    if yl - 0.3 < val < yl + 0.45:
                        yl = val + 0.22
            ax.text(xb, yl if low else 0.02, fmt.format(v.mean()),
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
                        mew=1.0, zorder=6, ls="", clip_on=False)   # above the axis line; zeros stay whole
            full = 5 if "out of 5" in ylab else 1 if ylab.startswith("Recall") else None
            if full:                                             # runs with all five features detected
                ax.text(xb, 1.06 * full, f"{int(np.isclose(v, full).sum())}/{len(v)}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_ylabel(ylab, fontsize=8)
        ax.text(0.004, 0.985, f"({'abc'[pi]})", transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold", zorder=5)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        if ylim:
            ax.set_ylim(*ylim)
            if "out of 5" in ylab:
                ax.set_yticks(range(6))
            elif ylim[1] < 2:
                ax.set_yticks(np.arange(0, 1.01, 0.2))
            if "out of 5" in ylab or ylab.startswith("Recall"):
                ax.text(0.04, 0.985, "Runs with all five features detected", transform=ax.transAxes,
                        ha="left", va="top", fontsize=7, style="italic", color=INK, zorder=5)
    axs[-1].set_xticks(xt, xl, fontsize=7.5)
    axs[-1].tick_params(axis="x", length=0, pad=4)
    axs[-1].set_xlim(-0.6, x - 0.7 - 0.4)
    for c, case, a, b in centres:
        tr = axs[0].get_xaxis_transform()
        axs[0].text(c, 1.06, case, transform=tr, ha="center", va="bottom", fontsize=8, fontweight="bold", linespacing=1.15)
        axs[0].plot([a - 0.05, b + 0.05], [1.035, 1.035], transform=tr, color=INK, lw=0.7, clip_on=False)
    h = [plt.Line2D([], [], ls="", marker=SH_MK[k], ms=4.5, mfc="white", mec=SH_COL[k], mew=1.0,
                    label=f"{k} source configuration{'s' if k > 1 else ''}") for k in SHOTS]
    h.insert(0, plt.Rectangle((0, 0), 1, 1, color="#bfbfbf", label="Mean of nine runs"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5 + (LM - RM) / FW / 2, 0.02 / FH), ncol=4,
               frameon=False, fontsize=7.5)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400)
    print(OUT / f"{name}.png")


if __name__ == "__main__":
    main()
