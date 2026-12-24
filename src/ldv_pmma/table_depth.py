"""Appendix table: reconstructed hole depth for every strategy of Figs. 7 and 9 (24 Dec, user).

Per reconstructed thickness map: minimum remaining thickness within 8 mm of each hole centre (as built, scan frame), the
rule of the full-scan table tab:fullscan-holes. Per strategy: median (min-max) over its nine runs (three start layouts x
three sets of source configurations, the same runs as the bars of Figs. 7 and 9); first rows: the three full-scan maps.

Usage:  python src/ldv_pmma/table_depth.py
Output: reports/2026-11_mssp_paper/tables/T_depth.tex
"""
from __future__ import annotations

import json

import numpy as np

from plot_funnel import BAL, SHOTS, STARTS, TAB, done
from score_inversions import PREP, thickness

HOLES = ("D1", "D2", "D3", "D4")
R_HOLE = 8.0
FULL = [("4 configurations", "v3"), ("2 configurations", "s2full"), ("1 configuration", "k1full")]
# (scenario, [(label, BAL row, 0 designed / 1 baseline)]): the bars of Figs. 7 and 9 (plot_bars.GROUPS)
GROUPS = [("(i) Fixed receiver budget", [("Static", 0, 1), ("Adaptive", 0, 0), ("Pre-planned", 1, 0), ("Random", 2, 0)]),
          ("(ii) Fixed acquisition budget", [("Static", 3, 1), ("Adaptive", 3, 0), ("Pre-planned", 4, 0)]),
          ("(iii) Fixed acquisition and inversion budgets", [("Static", 5, 1), ("Adaptive", 5, 0), ("Pre-planned", 6, 0)])]


def main():
    geo = json.loads((PREP / "geometry.json").read_text())
    R = np.load(PREP / "scatter.npz")["R"]
    O = 0.5 * (R.min(0) + R.max(0))
    D = {n: (d["x"] - O[0], d["y"] - O[1]) for n, d in geo["scatter"]["defects"].items() if n in HOLES}

    def minh(t):
        h, Xc, Yc, _ = thickness(t)
        X, Y = Xc * 1e3 - O[0], Yc * 1e3 - O[1]
        return [float(h[np.hypot(X - u, Y - v) < R_HOLE].min()) for u, v in (D[n] for n in HOLES)]

    L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r"& & D1 & D2 & D3 & D4 \\",
         r"\multicolumn{2}{@{}l}{As built} & 4.0 & 4.0 & through & 4.0 \\", r"\midrule",
         r"\multicolumn{6}{@{}l}{\emph{Full scan}} \\"]
    for lab, t in FULL:
        L.append(f"& {lab} & " + " & ".join(f"{v:.1f}" for v in minh(t)) + r" \\")
    for case, bars in GROUPS:
        L += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{case}}}}} \\"]
        for lab, r, w in bars:
            tags = [BAL[r](k, s)[w] for k in SHOTS for s in STARTS if all(done(t) for t in BAL[r](k, s))]
            M = np.array([minh(t) for t in tags])
            assert len(tags) == 9, (lab, case, len(tags))
            cells = [f"{np.median(M[:, j]):.1f} ({M[:, j].min():.1f}--{M[:, j].max():.1f})" for j in range(len(HOLES))]
            L.append(f"& {lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "T_depth.tex").write_text("\n".join(L) + "\n")
    print(TAB / "T_depth.tex")


if __name__ == "__main__":
    main()
