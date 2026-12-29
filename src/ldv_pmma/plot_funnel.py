"""Paper figure F10 (lab result at small budgets, exploratory): three cases from relaxed to strict.

F10a, forest plot (1 % false-indication rate only, changed 26 Nov): gain in features found (of 5) of a designed variant
over its baseline, per comparison:
  (i)   equal inversion cost   moving array, gradient moves (final 30 points, ~145 measured) vs static 30-point layouts;
                               moves planned beforehand on the background model (blue); random moves (grey control)
  (ii)  equal scan cost        adaptive points (3 batches of 10) re-inverted in one pass vs static 30; 30-point design
                               made beforehand (blue)
  (iii) equal scan + inversion adaptive as run vs the same protocol without design (progressive static, 33/33/34)
  (iv)  ~145 points            all positions visited by gradient (random: grey) moves, one pass, vs a jittered static
                               layout with the same number of points (4 and 2 shots only)
Per designed run: features found minus the mean of the baseline runs at the same shot setting. Diamond = mean over all
designed runs; grey line = worst to best run; small markers = mean per shot setting (4 / 2 / 1). Right: n designed runs and
runs finding all five (designed vs baseline). No interval (3-5 runs per shot setting; bootstrap dropped 26 Nov).
1 % rule: threshold = 99th percentile of the map's own anomaly |h - 10| over background cells (> 20 mm from every
feature), feature found if its peak within 8 mm exceeds it (plot_fixed_rate.found; exploratory).
T_funnel.tex (reports/.../tables): both rules, pooled gain, all five, one-sided Mann-Whitney p on values centred on the
baseline mean per shot setting, same-start pairs better/same/worse. Static 30 = STATIC30 of run_overview.

F10b, paired slope plots: each line one start layout, from its baseline to its designed variant (1 % rule); colour and
marker = shot setting; small vertical offsets separate equal values. (i) shows random moves to the left of the static start
and gradient moves to the right.

Usage:  python src/ldv_pmma/plot_funnel.py
Output: reports/2026-11_mssp_paper/figures/F10a_funnel.{pdf,png}, F10b_slopes.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_style import CAT, GRID, INK, MUTED, apply
from plot_fixed_rate import found
from run_overview import STATIC30
from score_inversions import INV, PREP

OUT = Path(__file__).resolve().parents[2] / "reports" / "2026-11_mssp_paper" / "figures"
S = json.loads((INV / "scores_v3.json").read_text())
SHOTS = (4, 2, 1)
SH_COL = {4: CAT[4], 2: CAT[2], 1: "#8c8c8c"}
SH_MK = {4: "o", 2: "s", 1: "^"}
J = ("j30a", "j30b", "j30c", "j30d")
Q1 = ("rc30", "j30a", "j30b", "j30c")
MV = {4: ("rc30", "j30a", "j30b", "x48a", "x48b", "x48c"), 2: ("rc30", "j30a", "j30b", "x48a", "x48c"), 1: ("rc30", "j30a", "j30b", "x48a", "x48c")}
MPF = {4: ("ad", "rn", ""), 2: ("a2", "r2", "s2"), 1: ("a1", "r1", "k1")}
AD = {4: ["a30"] + [f"q4a_{s}" for s in J], 2: ["s2a30"] + [f"q2a_{s}" for s in J], 1: [f"q1a_{s}" for s in Q1]}
LG = {4: [f"q4l_{s}" for s in J], 2: [f"q2l_{s}" for s in J], 1: [f"q1l_{s}" for s in Q1]}
PR = {4: ["n30"] + [f"q4n_{s}" for s in J], 2: ["s2n30"] + [f"q2n_{s}" for s in J], 1: [f"q1n_{s}" for s in Q1]}
PRL = {4: [f"q4n_{s}" for s in J], 2: [f"q2n_{s}" for s in J], 1: [f"q1n_{s}" for s in Q1]}
# same-start static runs (for the slope plots)
SAME_RI = {4: {"a30": "rc30", "q4a_j30a": "j30a", "q4a_j30b": "j30b"},
           2: {"s2a30": "s2rc30", "q2a_j30a": "s2j30a", "q2a_j30b": "s2j30b"},
           1: {f"q1a_{s}": f"q1s_{s}" for s in Q1}}

OD = {4: "od", 2: "o2", 1: "o1"}
SIM = {4: ["d30a", "d30b", "d30c"], 2: ["s2d30", "s2d30b", "s2d30c"], 1: ["q1d_rc30", "q1d_j30a", "q1d_j30b"]}
EV = {4: ("ad", "rn"), 2: ("a2", "r2"), 1: ("a1", "r1")}     # visited positions; runs that do not exist are skipped
ST30 = {k: STATIC30[k] for k in SHOTS}
PLAN = CAT[2]                                                  # designed beforehand (best-case model)
# (label, case annotation, designed, baseline, colour); log-criterion rows moved to the appendix (24 Nov)
COMP = [("(i) adaptive | staged", "equal inversion cost,\nmore scan time\n(moving array)",
         {k: [f"{MPF[k][0]}_{s}" for s in MV[k]] for k in SHOTS}, ST30, INK),
        ("(i) pre-planned | staged", "",
         {k: [f"{OD[k]}_{s}" for s in MV[k]] for k in SHOTS}, ST30, PLAN),
        ("(i) random | staged", "",
         {k: [f"{MPF[k][1]}_{s}" for s in MV[k]] for k in SHOTS}, ST30, MUTED),
        ("(ii) adaptive | one-pass", "equal scan time,\nmore inversion cost\n(batches of ten)",
         {k: [f"ri_{t}" for t in AD[k]] for k in SHOTS}, ST30, INK),
        ("(ii) pre-planned | one-pass", "", SIM, ST30, PLAN),
        ("(iii) adaptive | staged", "equal scan time\nand inversion cost\n(batches of ten)", AD, PR, INK),
        ("(iii) pre-planned | staged", "", {k: [f"pp{k}_{s}" for s in ("rc30", "j30a", "j30b")] for k in SHOTS}, PR, PLAN),
        ("dense: adaptive | one-pass", "~145 measured\nvs static | one-pass",
         {k: [f"ev_{EV[k][0]}_{s}" for s in MV[k]] for k in EV}, {k: [f"mj{k}_{s}" for s in MV[k]] for k in EV}, INK),
        ("dense: random | one-pass", "",
         {k: [f"ev_{EV[k][1]}_{s}" for s in MV[k]] for k in EV}, {k: [f"mj{k}_{s}" for s in MV[k]] for k in EV}, MUTED)]
done = lambda t: t in S and (INV / t / "result.npz").exists()
COMP = [(lab, case, {k: [t for t in v if done(t)] for k, v in D.items()}, {k: [t for t in v if done(t)] for k, v in B.items()}, col)
        for lab, case, D, B, col in COMP]


def scores(tags, cache, geo, O):
    out = []
    for t in tags:
        if t not in cache:
            cache[t] = (found(t, geo, O)[0], S[t]["found"])
        out.append(cache[t])
    return np.array(out, float)


def gain(des, base, r, rng=None):
    """Per-shot mean differences and the pooled (designed-n weighted) gain; rng: bootstrap resample within shot."""
    g, w = [], []
    for k in SHOTS:
        if not len(des.get(k, [])):
            continue
        d, b = des[k][:, r], base[k][:, r]
        if rng is not None:
            d, b = rng.choice(d, len(d)), rng.choice(b, len(b))
        g.append(d.mean() - b.mean()); w.append(len(d))
    return np.array(g), float(np.average(g, weights=w))


def shots_of(des):
    return [k for k in SHOTS if len(des.get(k, []))]


# same-start pairs (designed, baseline) per comparison, in COMP order; None = no natural pairing
PAIRS = [{k: [(f"{MPF[k][0]}_{s}", f"{MPF[k][2]}{s}") for s in MV[k]] for k in SHOTS},
         {k: [(f"{OD[k]}_{s}", f"{MPF[k][2]}{s}") for s in MV[k]] for k in SHOTS},
         {k: [(f"{MPF[k][1]}_{s}", f"{MPF[k][2]}{s}") for s in MV[k]] for k in SHOTS},
         {k: [(f"ri_{a}", st) for a, st in SAME_RI[k].items()] for k in SHOTS},
         None,
         {k: list(zip(AD[k], PR[k])) for k in SHOTS},
         {k: [(f"pp{k}_{s}", {4: "n30", 2: "s2n30", 1: "q1n_rc30"}[k] if s == "rc30" else f"q{k}n_{s}")    # (23 Dec)
              for s in ("rc30", "j30a", "j30b")] for k in SHOTS},
         {k: [(f"ev_{EV[k][0]}_{s}", f"mj{k}_{s}") for s in MV[k]] for k in EV},
         {k: [(f"ev_{EV[k][1]}_{s}", f"mj{k}_{s}") for s in MV[k]] for k in EV}]
TAB = OUT.parent / "tables"
SHORT = [c[0] for c in COMP]                                   # "(case) point choice | final inversion"
TEX = lambda t: t.replace("|", r"$\,|\,$")


def stats(des, base, pairs, r, cache, geo, O):
    """Rule r (0: 1 % rate, 1: v3): per-run gains, per-shot mean gains, pooled gain, all-five counts, MWU p, paired counts."""
    from scipy.stats import mannwhitneyu
    ks = shots_of(des)
    g = {k: des[k][:, r] - base[k][:, r].mean() for k in ks}           # designed runs, centred on the baseline mean
    gb = np.concatenate([base[k][:, r] - base[k][:, r].mean() for k in ks])
    allg = np.concatenate([g[k] for k in ks])
    five = (int(sum((des[k][:, r] == 5).sum() for k in ks)), len(allg),
            int(sum((base[k][:, r] == 5).sum() for k in ks)), len(gb))
    p = mannwhitneyu(allg, gb, alternative="greater").pvalue
    pc = None
    if pairs is not None:
        d = np.array([scores([a, b], cache, geo, O)[:, r] for k in ks for a, b in pairs.get(k, []) if done(a) and done(b)])
        pc = (int((d[:, 0] > d[:, 1]).sum()), int((d[:, 0] == d[:, 1]).sum()), int((d[:, 0] < d[:, 1]).sum()))
    return dict(g=g, per=[g[k].mean() for k in ks], ks=ks, pooled=allg.mean(), lo=allg.min(), hi=allg.max(),
                five=five, p=p, pc=pc)


def table(rows, st):
    """All runs (appendix): LaTeX tabular for both rules, pooled baselines (body only; float and caption in the section)."""
    f = lambda x: f"{x:+.2f}".replace("-", "$-$")
    fp = lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}" if x < 0.01 else f"{x:.2f}"
    L = [r"\begin{tabular}{@{}lr rrrr rrrr@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{1\,\% false-indication rate} & \multicolumn{4}{c}{2\,mm anomaly threshold}\\",
         r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
         r"comparison & $n$ & gain & all five & $p$ & paired & gain & all five & $p$ & paired\\", r"\midrule"]
    for (lab, case, col, des, base), s, short in zip(rows, st, SHORT):
        if case and len(L) > 6:
            L.append(r"\midrule")
        cells = [TEX(short), f"{s[0]['five'][1]}/{s[0]['five'][3]}"]
        for x in s:
            cells += [f(x["pooled"]), f"{x['five'][0]}/{x['five'][1]} vs {x['five'][2]}", fp(x["p"]),
                      "/".join(map(str, x["pc"])) if x["pc"] else "--"]
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(exist_ok=True)
    (TAB / "T_funnel_all.tex").write_text("% generated by src/ldv_pmma/plot_funnel.py, do not edit\n" + "\n".join(L) + "\n")
    print(TAB / "T_funnel_all.tex")


# Balanced design (26 Nov, log item 125): every row = the same 3 starts x 3 shot settings, each designed run paired with
# the baseline from the same start and shots. 1 shot: moving arrays start from s2<start> (static k1<start>), batch designs
# from f3<start> (static q1s_<start>).
STARTS = ("rc30", "j30a", "j30b")
MVP = {4: ("ad", "rn", "od"), 2: ("a2", "r2", "o2"), 1: ("a1", "r1", "o1")}
ST_MV = {4: "{s}", 2: "s2{s}", 1: "k1{s}"}
ST_B = {4: "{s}", 2: "s2{s}", 1: "q1s_{s}"}
SIMT = {4: dict(rc30="d30a", j30a="d30b", j30b="d30c"), 2: dict(rc30="s2d30", j30a="s2d30b", j30b="s2d30c"),
        1: {s: f"q1d_{s}" for s in STARTS}}
ada = lambda k, s: {4: "a30", 2: "s2a30", 1: "q1a_rc30"}[k] if s == "rc30" else f"q{k}a_{s}"
prog = lambda k, s: {4: "n30", 2: "s2n30", 1: "q1n_rc30"}[k] if s == "rc30" else f"q{k}n_{s}"
BAL = [lambda k, s: (f"{MVP[k][0]}_{s}", ST_MV[k].format(s=s)),          # (i) gradient moves vs static
       lambda k, s: (f"{MVP[k][2]}_{s}", ST_MV[k].format(s=s)),          # (i) planned beforehand vs static
       lambda k, s: (f"{MVP[k][1]}_{s}", ST_MV[k].format(s=s)),          # (i) random moves vs static
       lambda k, s: (f"ri_{ada(k, s)}", ST_B[k].format(s=s)),            # (ii) adaptive re-inverted vs static
       lambda k, s: (SIMT[k][s], ST_B[k].format(s=s)),                   # (ii) designed beforehand vs static
       lambda k, s: (ada(k, s), prog(k, s)),                             # (iii) adaptive as run vs progressive static
       lambda k, s: (f"pp{k}_{s}", prog(k, s)),                          # (iii) pre-planned staged vs progressive static (23 Dec)
       lambda k, s: (f"ev_{MVP[k][0]}_{s}", f"mj{k}_{s}"),               # (iv) gradient-visited vs same-size static
       lambda k, s: (f"ev_{MVP[k][1]}_{s}", f"mj{k}_{s}")]               # (iv) random-visited vs same-size static


def bstats(row, cache, geo, O):
    """Balanced paired statistics of one row for both rules; pairs whose runs are not finished/scored are left out."""
    from scipy.stats import binomtest
    pairs = [(k, *row(k, s)) for k in SHOTS for s in STARTS]
    pairs = [(k, a, b) for k, a, b in pairs if a in S and b in S and (INV / a / "result.npz").exists()
             and (INV / b / "result.npz").exists()]
    out = []
    for r in (0, 1):
        d = np.array([scores([a], cache, geo, O)[0, r] for _, a, _ in pairs])
        b = np.array([scores([bb], cache, geo, O)[0, r] for _, _, bb in pairs])
        g = d - b; ks = np.array([k for k, _, _ in pairs])
        nb, ns, nw = int((g > 0).sum()), int((g == 0).sum()), int((g < 0).sum())
        p = binomtest(nb, nb + nw, 0.5, alternative="greater").pvalue if nb + nw else 1.0
        out.append(dict(n=len(g), pooled=g.mean(), lo=g.min(), hi=g.max(), ks=[k for k in SHOTS if (ks == k).any()],
                        per=[g[ks == k].mean() for k in SHOTS if (ks == k).any()],
                        comp=(int((d == 5).sum()), int((b == 5).sum())), pc=(nb, ns, nw), p=p))
    return out


def btable(st, idx, fname, head=r"1\,\% false-indication rate (Fig.~\ref{fig:funnel})"):
    f = lambda x: f"{x:+.2f}".replace("-", "$-$")
    fp = lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}" if x < 0.01 else f"{x:.2f}"
    L = [r"\begin{tabular}{@{}lr rrrr rrrr@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{" + head + r"} & \multicolumn{4}{c}{2\,mm anomaly threshold}\\",
         r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
         r"comparison & $n$ & gain & all 5 detected & pairs & $p$ & gain & all 5 detected & pairs & $p$\\", r"\midrule"]
    for i in idx:
        case, s, short = COMP[i][1], st[i], SHORT[i]
        if case and len(L) > 6:
            L.append(r"\midrule")
        cells = [TEX(short), str(s[0]["n"])]
        for x in s:
            cells += [f(x["pooled"]), f"{x['comp'][0]} vs {x['comp'][1]}", "/".join(map(str, x["pc"])), fp(x["p"])]
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(exist_ok=True)
    (TAB / fname).write_text("% generated by src/ldv_pmma/plot_funnel.py, do not edit\n" + "\n".join(L) + "\n")
    print(TAB / fname)


def forest(cache, geo, O):
    """F10a: 1 % false-indication rate only; diamond = mean gain, line = worst to best run, small markers = per-shot means."""
    rows = []
    for lab, case, D, B, col in COMP:
        rows.append((lab, case, col, {k: scores(D[k], cache, geo, O) for k in D if D[k]},
                     {k: scores(B[k], cache, geo, O) for k in B if B[k]}))
    table(rows, [[stats(des, base, pr, r, cache, geo, O) for r in (0, 1)] for (_, _, _, des, base), pr in zip(rows, PAIRS)])
    st = [bstats(row, cache, geo, O) for row in BAL]
    btable(st, range(7), "T_funnel.tex")                                   # cases (i)-(iii): Fig. 7
    btable(st, (7, 8), "T_visited.tex", head=r"1\,\% false-indication rate")  # case (iv): appendix
    rows, st = rows[:7], st[:7]
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    fig.subplots_adjust(left=0.32, right=0.80, top=0.98, bottom=0.17)
    ys = -np.arange(len(rows), dtype=float)
    off = {4: 0.17, 2: 0.0, 1: -0.17}
    # case groups: shaded bands across label column and plot, case name in its own column on the left
    starts = [i for i, v in enumerate(rows) if v[1]] + [len(rows)]
    band = matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for g, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        top, bot = ys[a] + 0.5, ys[b - 1] - 0.5
        if g % 2 == 0:
            ax.add_patch(plt.Rectangle((0.005, bot), 0.99 - 0.005, top - bot, transform=band, color="#f1f1f1", zorder=0,
                                       clip_on=False, lw=0))
        roman = rows[a][0].split(")")[0] + ")"
        fig.text(0.012, (top + bot) / 2, f"{roman}\n" + rows[a][1], transform=band, fontsize=7.5, color=INK, va="center",
                 ha="left")
    for y, (lab, case, col, des, base), s in zip(ys, rows, st):
        x = s[0]
        ax.plot([x["lo"], x["hi"]], [y] * 2, color="#c9c9c9", lw=2.2, zorder=1, solid_capstyle="round")
        for k, v in zip(x["ks"], x["per"]):
            ax.plot(v, y + off[k], SH_MK[k], ms=4.5, mfc="white", mec=SH_COL[k], mew=1.1, zorder=3)
        ax.plot(x["pooled"], y, "D", ms=7.5, color=col, mec="white", mew=0.8, zorder=4)
        a, b = x["comp"]
        ax.annotate(f"all 5 found\n{a} vs {b}", (1.0, y), xycoords=ax.get_yaxis_transform(), xytext=(8, 0),
                    textcoords="offset points", fontsize=7, color=INK, va="center")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(ys, [v[0].split(") ", 1)[1] for v in rows], fontsize=7.5)
    for t, v in zip(ax.get_yticklabels(), rows):
        t.set_color(v[2])
    ax.set_ylim(ys[-1] - 0.5, ys[0] + 0.5)
    ax.set_xlabel("gain in features found (of 5) over the same-start baseline, 1 % false-indication rate")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    h = [plt.Line2D([], [], color=INK, ls="", marker="D", ms=7, mec="white", label="mean gain"),
         plt.Line2D([], [], color="#c9c9c9", lw=2.2, label="worst to best pair")]
    h += [plt.Line2D([], [], ls="", marker=SH_MK[k], ms=5, mfc="white", mec=SH_COL[k], mew=1.1,
                     label=f"mean, {k} shot{'s' if k > 1 else ''}") for k in SHOTS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False, fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"F10a_funnel.{ext}", dpi=200, bbox_inches="tight")
    print(OUT / "F10a_funnel.png")
    for (lab, *_), s in zip(rows, st):
        print(lab.replace("\n", " "), [(x["n"], round(x["pooled"], 2), x["comp"], x["pc"], round(x["p"], 4)) for x in s])


def badstart(cache, geo, O):
    """Case (i) by start type: regular/jittered starts (rc30, j30a, j30b) vs random starts (x48a-c), static start ->
    adaptive / random / pre-planned moves; adaptive vs random: same-start pairs and sign test. One table per rule:
    T_badstart.tex (1 % false-indication rate, main text), T_badstart_2mm.tex (fixed 2 mm amplitude, appendix)."""
    from scipy.stats import binomtest
    sc = lambda t, r: scores([t], cache, geo, O)[0, r] if done(t) else np.nan
    groups = [("well-spread", ("rc30", "j30a", "j30b")), ("clustered", ("x48a", "x48b", "x48c"))]
    names = [TEX(n) for n in ("static | one-pass", "adaptive | staged", "random | staged", "pre-planned | staged")]
    for r, fname in ((0, "T_badstart_full.tex"), (1, "T_badstart_2mm.tex")):
        cols = []
        for gname, starts in groups:
            A = np.array([[sc(t, r) for t in (ST_MV[k].format(s=s), f"{MVP[k][0]}_{s}", f"{MVP[k][1]}_{s}", f"{MVP[k][2]}_{s}")]
                          for s in starts for k in SHOTS if all(done(t) for t in (ST_MV[k].format(s=s), f"{MVP[k][0]}_{s}", f"{MVP[k][1]}_{s}"))])
            cols.append(A)
        L = [r"\begin{tabular}{@{}l rr rr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{" + groups[0][0] + r" initial layouts ($n=" + str(len(cols[0])) + r"$)} & \multicolumn{2}{c}{"
             + groups[1][0] + r" initial layouts ($n=" + str(len(cols[1])) + r"$)}\\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r" & detected & all 5 detected & detected & all 5 detected\\", r"\midrule"]
        for j, nm in enumerate(names):
            cells = [nm]
            for A in cols:
                v = A[:, j]; m = ~np.isnan(v)
                cells += [f"{v[m].mean():.2f}", f"{int((v[m] == 5).sum())}/{int(m.sum())}"]
            L.append(" & ".join(cells) + r"\\")
        cells = ["adaptive vs random, pairs ($p$)"]
        for A in cols:
            g = A[:, 1] - A[:, 2]; nb, nw = int((g > 0).sum()), int((g < 0).sum())
            p = binomtest(nb, nb + nw, 0.5, alternative="greater").pvalue if nb + nw else 1.0
            cells.append(r"\multicolumn{2}{c}{" + f"{nb}/{len(g) - nb - nw}/{nw} ({p:.3f})" + "}")
        L += [r"\midrule", " & ".join(cells) + r"\\", r"\bottomrule", r"\end{tabular}"]
        (TAB / fname).write_text("% generated by src/ldv_pmma/plot_funnel.py, do not edit\n" + "\n".join(L) + "\n")
        print(TAB / fname)
        if r == 0:                                         # main text: all-5 counts only; designed moves from random starts bold
            B = lambda txt, on: r"\textbf{" + txt + "}" if on else txt
            M = [r"\begin{tabular}{@{}l cc@{}}", r"\toprule",
                 r" & \shortstack{Well-spread initial layouts\\($n=" + str(len(cols[0])) + r"$)}"
                 r" & \shortstack{Clustered initial layouts\\($n=" + str(len(cols[1])) + r"$)}\\",
                 r"\midrule"]
            for j, nm in enumerate(("Static layout", "Adaptive moves", "Random moves", "Pre-planned moves")):
                cells = [nm]
                for c, A in enumerate(cols):
                    v = A[:, j]; m = ~np.isnan(v)
                    cells.append(B(str(int((v[m] == 5).sum())), c == 1 and j in (1, 3)))
                M.append(" & ".join(cells) + r"\\")
            cells = ["Adaptive vs random moves"]                 # main text: no p-value (29 Nov reporting rule)
            for c, A in enumerate(cols):
                g = A[:, 1] - A[:, 2]; nb, nw = int((g > 0).sum()), int((g < 0).sum())
                cells.append(B(f"{nb}/{len(g) - nb - nw}/{nw}", c == 1))
            M += [r"\midrule", " & ".join(cells) + r"\\", r"\bottomrule", r"\end{tabular}"]
            (TAB / "T_badstart.tex").write_text("% generated by src/ldv_pmma/plot_funnel.py, do not edit\n" + "\n".join(M) + "\n")
            print(TAB / "T_badstart.tex")

def headtohead(cache, geo, O):
    """Head-to-head comparisons between designed strategies (T_headtohead.tex, appendix): same start layout and shots,
    both rules; two-sided sign test (no preferred direction between two designed strategies)."""
    from scipy.stats import binomtest
    E3, RS = ("rc30", "j30a", "j30b"), ("x48a", "x48b", "x48c")
    mv = lambda i: (lambda k, s: f"{MVP[k][i]}_{s}")
    ri = lambda k, s: f"ri_{ada(k, s)}"
    rows = [("Q1", "adaptive points: one-pass vs staged", ri, ada, E3),          # three questions since 29 Nov
            ("Q1", "adaptive moves vs adaptive points, one-pass", mv(0), ri, E3),
            ("Q2", "adaptive vs random moves, well-spread layouts", mv(0), mv(1), E3),
            ("Q2", "adaptive vs random moves, clustered layouts", mv(0), mv(1), RS),
            ("Q2", "pre-planned vs random moves, well-spread layouts", mv(2), mv(1), E3),
            ("Q2", "pre-planned vs random moves, clustered layouts", mv(2), mv(1), RS),
            ("Q2", "adaptive vs pre-planned moves, well-spread layouts", mv(0), mv(2), E3),
            ("Q2", "adaptive vs pre-planned moves, clustered layouts", mv(0), mv(2), RS),
            ("Q2", "adaptive vs pre-planned points, one-pass", ri, lambda k, s: SIMT[k][s], E3),
            ("Q2", "adaptive vs pre-planned points, staged", ada, lambda k, s: f"pp{k}_{s}", E3)]
    f = lambda x: f"{x:+.2f}".replace("-", "$-$")
    L = [r"\begin{tabular}{@{}llr rrr rrr@{}}", r"\toprule",
         r" & & & \multicolumn{3}{c}{1\,\% false-indication rate} & \multicolumn{3}{c}{2\,mm anomaly threshold}\\",
         r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
         r" & comparison & $n$ & diff. & pairs & $p$ & diff. & pairs & $p$\\", r"\midrule"]
    last = None
    for q, lab, fa, fb, starts in rows:
        pr = [(fa(k, s), fb(k, s)) for s in starts for k in SHOTS]
        pr = [(a, b) for a, b in pr if done(a) and done(b)]
        if last and q != last:
            L.append(r"\midrule")
        last = q
        cells = [q, lab, str(len(pr))]
        for r in (0, 1):
            g = np.array([scores([a], cache, geo, O)[0, r] - scores([b], cache, geo, O)[0, r] for a, b in pr])
            nb, nw = int((g > 0).sum()), int((g < 0).sum())
            p = binomtest(nb, nb + nw, 0.5).pvalue if nb + nw else 1.0
            cells += [f(g.mean()), f"{nb}/{len(g) - nb - nw}/{nw}", f"{p:.2f}"]
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "T_headtohead.tex").write_text("% generated by src/ldv_pmma/plot_funnel.py, do not edit\n" + "\n".join(L) + "\n")
    print(TAB / "T_headtohead.tex")


def slopes(cache, geo, O):
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.4), sharey=True, layout="constrained")
    panels = [("(i) Fixed receiver budget", ["Random |\nstaged", "Static |\none-pass", "Adaptive |\nstaged"],
               [(k, (f"{MPF[k][1]}_{s}", f"{MPF[k][2]}{s}", f"{MPF[k][0]}_{s}")) for k in SHOTS for s in MV[k]]),
              ("(ii) Fixed acquisition budget", ["Static |\none-pass", "Adaptive |\none-pass"],
               [(k, (st, f"ri_{a}")) for k in SHOTS for a, st in SAME_RI[k].items()]),
              ("(iii) Fixed acquisition and inversion budgets", ["Static |\nstaged", "Adaptive |\nstaged"],
               [(k, (p, a)) for k in SHOTS for a, p in zip(AD[k], PR[k])])]
    for ax, (title, xl, rows) in zip(axs, panels):
        vals = [(k, [scores([t], cache, geo, O)[0, 0] for t in tags]) for k, tags in rows]
        # small offsets so equal paths do not hide each other
        seen = {}
        for k, v in vals:
            key = tuple(v); n = seen.get(key, 0); seen[key] = n + 1
            off = 0.07 * ((n + 1) // 2) * (1 if n % 2 else -1)
            x = np.arange(len(v))
            ax.plot(x, np.array(v) + off, "-", color=SH_COL[k], lw=1.0, alpha=0.8, zorder=2)
            ax.plot(x, np.array(v) + off, SH_MK[k], color=SH_COL[k], ms=4, mec="white", mew=0.4, zorder=3)
        up = sum(v[-1] > v[-2] for _, v in vals); eq = sum(v[-1] == v[-2] for _, v in vals); dn = sum(v[-1] < v[-2] for _, v in vals)
        ax.text(0.98, 0.03, f"Higher {up}, same {eq}, lower {dn}", transform=ax.transAxes, ha="right", fontsize=7, color=INK)
        if len(xl) == 3:
            upr = sum(v[0] > v[1] for _, v in vals); eqr = sum(v[0] == v[1] for _, v in vals); dnr = sum(v[0] < v[1] for _, v in vals)
            ax.text(0.02, 0.97, f"Random vs static:\nhigher {upr}, same {eqr}, lower {dnr}", transform=ax.transAxes,
                    fontsize=7, color=MUTED, va="top")
        ax.set_xticks(range(len(xl)), xl, fontsize=7.5)
        ax.set_xlim(-0.3, len(xl) - 0.7)
        ax.set_title(title, fontsize=8, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axs[0].set_ylabel("Features found (of 5)\nfalse-indication rate 1 %")
    axs[0].set_ylim(0.4, 6.0); axs[0].set_yticks(range(1, 6))
    h = [plt.Line2D([], [], color=SH_COL[k], marker=SH_MK[k], ms=4, label=f"{k} configuration{'s' if k > 1 else ''}") for k in SHOTS]
    fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"F10b_slopes.{ext}", dpi=200)
    print(OUT / "F10b_slopes.png")


def main():
    apply()
    geo = json.loads((PREP / "geometry.json").read_text())["scatter"]["defects"]
    R = np.load(PREP / "scatter.npz")["R"]
    O = 0.5 * (R.min(0) + R.max(0))
    cache = {}
    forest(cache, geo, O)
    badstart(cache, geo, O)
    headtohead(cache, geo, O)
    slopes(cache, geo, O)


if __name__ == "__main__":
    main()
