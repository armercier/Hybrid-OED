"""Paper figure F10c (appendix): precision, recall and RMS to the full scan, for the comparisons of Fig. 7 (F10a).

Per map, inside |u| < 140, |v| < 90 mm (3 mm map), anomaly a = |h - 10 mm|, one threshold tau = 2 mm (main text since 1 Dec, user; was 3 mm, the found threshold of
the fixed-amplitude rule v3):
  recall      features with a > tau within 8 mm of their centre, out of 5 (= v3 found / 5)
  false       false indications (NDT false calls): connected regions (8-neighbour) of a > tau inside the scoring area that
              touch no 20 mm feature zone; a region reaching into a zone belongs to that feature (oversized indication,
              not a false call); regions smaller than min_cells are not reported (default 1: all)
  precision   found / (found + false); 1 when the map has no indication at all
  RMS         RMS of h - h_v3 over the whole scoring area, h_v3 = blind 4-shot full scan (best full-scan map)
Same balanced pairs as F10a (3 starts x 3 shot settings, same-start baseline); gain = designed - baseline (RMS: baseline -
designed, i.e. positive = closer to the full scan). Pairs better/same/worse, one-sided sign test.
Robustness: the same table with tau = 3 mm (the former main threshold) is printed on stdout.

Usage:  python src/ldv_pmma/plot_precision.py
Output: reports/2026-11_mssp_paper/figures/F10c_precision.{pdf,png}, tables/T_precision.tex (appendix, with p),
        tables/T_precision_main.tex (main text, Table 1: paired gains for Figs. 7 and 8, i.e. plot_bars.py),
        ldv_pmma_results/inversion/scores_pr.json
"""
from __future__ import annotations

import json

import numpy as np
from scipy import ndimage
from scipy.stats import binomtest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_style import GRID, INK, apply
from plot_funnel import BAL, COMP, OUT, SH_COL, SH_MK, SHOTS, SHORT, STARTS, TAB, TEX, MVP, ST_MV, S, done
from score_inversions import INV, PREP, thickness

FEAT = ("D1", "D2", "D3", "D4", "M1")
TAU, R_FOUND, R_BG = 2.0, 8.0, 20.0


def pr_scores(tags, tau=TAU, min_cells=1):
    geo = json.loads((PREP / "geometry.json").read_text())["scatter"]["defects"]
    R = np.load(PREP / "scatter.npz")["R"]
    O = 0.5 * (R.min(0) + R.max(0))
    ref = thickness("v3")[0]
    out = {}
    for t in tags:
        h, Xc, Yc, _ = thickness(t)
        X, Y = Xc * 1e3 - O[0], Yc * 1e3 - O[1]
        a = np.abs(h - 10.0)
        inner = (np.abs(X) < 140) & (np.abs(Y) < 90)
        r = np.array([np.hypot(X - geo[n]["x"] + O[0], Y - geo[n]["y"] + O[1]) for n in FEAT])
        tp = int(sum(a[r[i] < R_FOUND].max() > tau for i in range(len(FEAT))))
        lab, n = ndimage.label((a > tau) & inner, structure=np.ones((3, 3)))
        idx = np.arange(1, n + 1)
        near = ndimage.maximum(r.min(0) <= R_BG, lab, idx) if n else []     # region touches a feature zone
        size = ndimage.sum(np.ones_like(a), lab, idx) if n else []
        nf = int(sum((not t) and z >= min_cells for t, z in zip(near, size)))
        out[t] = dict(recall=tp / len(FEAT), false=nf, precision=tp / (tp + nf) if tp + nf else 1.0,
                      rms=float(np.sqrt(np.mean((h - ref)[inner] ** 2))))
    return out


METRICS = (("recall", 1), ("precision", 1), ("false", -1), ("rms", -1))     # sign: +1 higher is better, -1 lower is better


def row_stats(row, P):
    pairs = [row(k, s) for k in SHOTS for s in STARTS]
    pairs = [(k, a, b) for k, (a, b) in zip([k for k in SHOTS for _ in STARTS], pairs) if done(a) and done(b)]
    ks = np.array([k for k, _, _ in pairs])
    res = {}
    extra = (("found1", 1), ("cells", -1)) if "found1" in next(iter(P.values())) else ()
    for m, sg in METRICS + extra:
        g = sg * np.array([P[a][m] - P[b][m] for _, a, b in pairs])
        nb, ns, nw = int((g > 1e-9).sum()), int((np.abs(g) <= 1e-9).sum()), int((g < -1e-9).sum())
        p = binomtest(nb, nb + nw, 0.5, alternative="greater").pvalue if nb + nw else 1.0
        res[m] = dict(g=g, mean=g.mean(), lo=g.min(), hi=g.max(), pc=(nb, ns, nw), p=p,
                      per={k: g[ks == k].mean() for k in SHOTS if (ks == k).any()},
                      des=np.mean([P[a][m] for _, a, _ in pairs]), base=np.mean([P[b][m] for _, _, b in pairs]))
    res["n"] = len(pairs)
    res["nfalse"] = (np.mean([P[a]["false"] for _, a, _ in pairs]), np.mean([P[b]["false"] for _, _, b in pairs]))
    return res


def write_table(st, idx):
    f2 = lambda x: f"{x:+.2f}".replace("-", "$-$")
    fp = lambda x: f"{x:.3f}" if x < 0.01 else f"{x:.2f}"
    L = [r"\begin{tabular}{@{}lr rrr rrr rrr rrr rrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{recall} & \multicolumn{3}{c}{precision} & \multicolumn{3}{c}{false calls}"
         r" & \multicolumn{3}{c}{RMS to full scan} & \multicolumn{3}{c}{cells $a>1$\,mm}\\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}\cmidrule(l){15-17}",
         r"comparison & $n$ & gain & pairs & $p$ & gain & pairs & $p$ & fewer & pairs & $p$ & reduction & pairs & $p$"
         r" & fewer & pairs & $p$\\",
         r"\midrule"]
    M = [r"\begin{tabular}{@{}l ccc cc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Fig.~\ref{fig:funnel}} & \multicolumn{2}{c}{Fig.~\ref{fig:precision}}\\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
         r"comparison & detected (1\,\%) & fewer false calls & RMS reduction (mm) & recall (of 5) & precision\\", r"\midrule"]
    for i in idx:
        s = st[i]
        if COMP[i][1] and len(L) > 6:
            L.append(r"\midrule"); M.append(r"\midrule")
        cells = [TEX(SHORT[i]), str(s["n"])]
        for m in [m for m, _ in METRICS] + ["cells"]:
            x = s[m]
            cells += [f2(x["mean"]) if m != "cells" else f"{x['mean']:+.0f}".replace("-", "$-$"),
                      "/".join(map(str, x["pc"])), fp(x["p"])]
        L.append(" & ".join(cells) + r"\\")
        pc = lambda m: "/".join(map(str, s[m]["pc"]))
        M.append(" & ".join([TEX(SHORT[i]), f"{f2(s['found1']['mean'])} ({pc('found1')})",
                             f"{f2(s['false']['mean'])} ({pc('false')})", f"{f2(s['rms']['mean'])} ({pc('rms')})",
                             f"{f2(5 * s['recall']['mean'])} ({pc('recall')})",
                             f"{f2(s['precision']['mean'])} ({pc('precision')})"]) + r"\\")
    M += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "T_precision_main.tex").write_text("% generated by src/ldv_pmma/plot_precision.py, do not edit\n" + "\n".join(M) + "\n")
    L += [r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(exist_ok=True)
    (TAB / "T_precision.tex").write_text("% generated by src/ldv_pmma/plot_precision.py, do not edit\n" + "\n".join(L) + "\n")
    print(TAB / "T_precision.tex")


def figure(st, idx):
    rows = [COMP[i] for i in idx]
    st = [st[i] for i in idx]
    fig, axs = plt.subplots(1, 4, figsize=(8.6, 4.4), sharey=True)
    fig.subplots_adjust(left=0.33, right=0.99, top=0.92, bottom=0.13, wspace=0.10)
    ys = -np.arange(len(rows), dtype=float)
    off = {4: 0.17, 2: 0.0, 1: -0.17}
    starts = [i for i, v in enumerate(rows) if v[1]] + [len(rows)]
    titles = {"recall": "recall gain", "precision": "precision gain", "false": "fewer false\nindications",
              "rms": "RMS reduction to\nfull scan (mm)"}
    band = matplotlib.transforms.blended_transform_factory(fig.transFigure, axs[0].transData)
    for g, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        top, bot = ys[a] + 0.5, ys[b - 1] - 0.5
        if g % 2 == 0:
            axs[0].add_patch(plt.Rectangle((0.005, bot), 0.99 - 0.005, top - bot, transform=band, color="#f1f1f1",
                                           zorder=0, clip_on=False, lw=0))
        fig.text(0.012, (top + bot) / 2, rows[a][0].split(")")[0] + ")\n" + rows[a][1], transform=band, fontsize=7,
                 color=INK, va="center", ha="left")
    for ax, (m, _) in zip(axs, METRICS):
        ax.set_facecolor("none")
        for y, (lab, case, D, B, col), s in zip(ys, rows, st):
            x = s[m]
            ax.plot([x["lo"], x["hi"]], [y] * 2, color="#c9c9c9", lw=2.2, zorder=1, solid_capstyle="round")
            for k, v in x["per"].items():
                ax.plot(v, y + off[k], SH_MK[k], ms=4.5, mfc="white", mec=SH_COL[k], mew=1.1, zorder=3)
            ax.plot(x["mean"], y, "D", ms=7.5, color=col, mec="white", mew=0.8, zorder=4)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(titles[m], fontsize=8, loc="left")
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_ylim(ys[-1] - 0.5, ys[0] + 0.5)
    axs[0].set_yticks(ys, [v[0].split(") ", 1)[1] for v in rows], fontsize=7.5)
    for t, v in zip(axs[0].get_yticklabels(), rows):
        t.set_color(v[4])
    h = [plt.Line2D([], [], color=INK, ls="", marker="D", ms=7, mec="white", label="mean gain"),
         plt.Line2D([], [], color="#c9c9c9", lw=2.2, label="worst to best pair")]
    h += [plt.Line2D([], [], ls="", marker=SH_MK[k], ms=5, mfc="white", mec=SH_COL[k], mew=1.1,
                     label=f"mean, {k} shot{'s' if k > 1 else ''}") for k in SHOTS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False, fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"F10c_precision.{ext}", dpi=200, bbox_inches="tight")
    print(OUT / "F10c_precision.png")


def badstart(P):
    """Case (i) from random starts (x48a-c): mean precision / recall / RMS per strategy, printed only."""
    for name, starts in (("even", ("rc30", "j30a", "j30b")), ("random", ("x48a", "x48b", "x48c"))):
        for j, lab in ((None, "static | one-pass"), (0, "adaptive | staged"), (1, "random | staged"), (2, "pre-planned | staged")):
            tags = [ST_MV[k].format(s=s) if j is None else f"{MVP[k][j]}_{s}" for s in starts for k in SHOTS]
            tags = [t for t in tags if t in P]
            print(f"  {name:6s} {lab:22s} n={len(tags)} recall {np.mean([P[t]['recall'] for t in tags]):.2f} "
                  f"precision {np.mean([P[t]['precision'] for t in tags]):.2f} false {np.mean([P[t]['false'] for t in tags]):.1f} "
                  f"RMS {np.mean([P[t]['rms'] for t in tags]):.3f}")


def main():
    apply()
    tags = sorted(t for t in S if done(t) and thickness(t) is not None)
    P = pr_scores(tags)
    from plot_funnel import scores
    geo = json.loads((PREP / "geometry.json").read_text())["scatter"]["defects"]
    R = np.load(PREP / "scatter.npz")["R"]
    O = 0.5 * (R.min(0) + R.max(0))
    for t in P:                                            # features found at the 1 % false-indication rate (F10a)
        P[t]["found1"] = int(scores([t], {}, geo, O)[0, 0])
        P[t]["cells"] = S[t]["false_alarm"]                # fixed 3 mm rule (v3): background cells with a > 1 mm
    (INV / "scores_pr.json").write_text(json.dumps(P, indent=1))
    st = [row_stats(row, P) for row in BAL]
    write_table(st, range(7))
    # figure(st, range(6))   # F10c gain plot replaced by plot_bars.py (29 Nov)
    for lab, s in zip(SHORT, st):
        print(f"{lab:28s} n={s['n']} " + "  ".join(f"{m} {s[m]['des']:.2f} vs {s[m]['base']:.2f} ({s[m]['mean']:+.2f}, "
                                                    f"{'/'.join(map(str, s[m]['pc']))}, p={s[m]['p']:.3f})" for m, _ in METRICS)
              + f"  false {s['nfalse'][0]:.1f} vs {s['nfalse'][1]:.1f}")
    print("full scans:", {t: P[t] for t in ("v3", "s2full", "k1full")})
    print(f"bad start, tau = {TAU:g} mm:"); badstart(P)
    Pm = pr_scores(tags, TAU, 2)
    print("min 2 cells:")
    for lab, row in zip(SHORT, BAL):
        s = row_stats(row, Pm)
        print(f"  {lab:28s} " + "  ".join(f"{m} {s[m]['des']:.2f} vs {s[m]['base']:.2f} ({'/'.join(map(str, s[m]['pc']))}, p={s[m]['p']:.3f})"
                                          for m in ("precision", "false")))
    P2 = pr_scores(tags, 3.0)
    print("tau = 3 mm:")
    for lab, row in zip(SHORT, BAL):
        s = row_stats(row, P2)
        print(f"  {lab:28s} " + "  ".join(f"{m} {s[m]['mean']:+.2f} ({'/'.join(map(str, s[m]['pc']))}, p={s[m]['p']:.3f})"
                                          for m in ("recall", "precision", "false")))
    print("bad start, tau = 3 mm:"); badstart(P2)


if __name__ == "__main__":
    main()
