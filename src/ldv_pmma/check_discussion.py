"""Checks behind three discussion points (29 Nov, local session; uses only result.npz / settings.json, no eegdevtest).

1. Do 30-point adaptive designs (cases ii, iii) leave coverage gaps where the false calls appear?
   Distance from every background cell and from every false-call region to the nearest measured point.
2. Why do pre-planned points (case ii) find fewer features with fewer shots? Per missed feature: peak of a within 25 mm
   at most 10 mm away (located but weak) or farther (not located). The pre-planned layouts themselves are on eegdevtest.
3. Do the 1-shot intermediate models guide the design worse? Design-round logs of the adaptive batch runs.

Usage:  python3 src/ldv_pmma/check_discussion.py      (prints the numbers quoted in sec8_discussion.tex)
"""
from __future__ import annotations

import json

import numpy as np
from scipy import ndimage

from plot_funnel import SHOTS, SIMT, ST_B, STARTS, ada, prog
from score_inversions import INV, PREP, thickness

FEAT = ("D1", "D2", "D3", "D4", "M1")
TAU = 2.0                                  # false-call threshold (mm), as plot_precision.TAU (3 mm until 1 Dec)
geo = json.loads((PREP / "geometry.json").read_text())["scatter"]["defects"]
R = np.load(PREP / "scatter.npz")["R"]
O = 0.5 * (R.min(0) + R.max(0))


def grid(tag):
    h, Xc, Yc, _ = thickness(tag)
    X, Y = Xc * 1e3 - O[0], Yc * 1e3 - O[1]
    r = np.array([np.hypot(X - geo[n]["x"] + O[0], Y - geo[n]["y"] + O[1]) for n in FEAT])
    return np.abs(h - 10.0), X, Y, r, (np.abs(X) < 140) & (np.abs(Y) < 90)


def check1():
    def pts(tag):
        return (R - O)[np.load(INV / tag / "result.npz")["measured"].astype(bool)]

    def one(tag, P):
        a, X, Y, r, inner = grid(tag)
        rmin = r.min(0)
        dp = np.min(np.hypot(X[..., None] - P[:, 0], Y[..., None] - P[:, 1]), -1)
        bg = inner & (rmin > 20)
        lab, n = ndimage.label((a > TAU) & inner, structure=np.ones((3, 3)))
        fc = [dp[lab == i].mean() for i in range(1, n + 1) if not (rmin[lab == i] <= 20).any()]
        nn = np.sort(np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)), 1)[:, 1]
        return dict(gap=dp[bg].mean(), gap95=np.percentile(dp[bg], 95), nn=np.median(nn), fc=fc, bg=dp[bg])

    print("Check 1: coverage and false calls, adaptive vs static (30 points)")
    for case, des, base in (("ii", lambda k, s: f"ri_{ada(k, s)}", lambda k, s: ST_B[k].format(s=s)),
                            ("iii", ada, prog)):
        rows = [(one(des(k, s), pts(ada(k, s))), one(base(k, s), pts(prog(k, s)))) for k in SHOTS for s in STARTS]
        for key, lab in (("gap", "mean distance background -> nearest point"), ("gap95", "95th percentile"),
                         ("nn", "median nearest-neighbour spacing")):
            print(f"  ({case}) {lab}: adaptive {np.mean([d[key] for d, _ in rows]):.1f} mm, "
                  f"static {np.mean([b[key] for _, b in rows]):.1f} mm")
        fd = np.concatenate([d["fc"] for d, _ in rows]); fs = np.concatenate([b["fc"] for _, b in rows])
        bd = np.concatenate([d["bg"] for d, _ in rows]); bs = np.concatenate([b["bg"] for _, b in rows])
        print(f"  ({case}) false calls: adaptive {len(fd) / 9:.1f}, static {len(fs) / 9:.1f} per map; median distance to "
              f"nearest point {np.median(fd):.1f} vs {np.median(fs):.1f} mm (background cells {np.median(bd):.1f} / "
              f"{np.median(bs):.1f} mm); share in the farthest quarter of the background {np.mean(fd > np.percentile(bd, 75)):.2f}"
              f" vs {np.mean(fs > np.percentile(bs, 75)):.2f}")


def check2():
    def feats(tag):
        a, X, Y, r, inner = grid(tag)
        thr = np.percentile(a[inner & (r.min(0) > 20)], 99)
        out = {}
        for i, n in enumerate(FEAT):
            j = np.argmax(np.where(r[i] < 25, a, -1))
            out[n] = (a[r[i] < 8].max() > thr, r[i].flat[j])
        return out

    print("Check 2: missed features by shot setting (1 % rule), case (ii)")
    for lab, f in (("pre-planned", lambda k, s: SIMT[k][s]), ("adaptive", lambda k, s: f"ri_{ada(k, s)}"),
                   ("static", lambda k, s: ST_B[k].format(s=s))):
        for k in SHOTS:
            F = [feats(f(k, s)) for s in STARTS]
            miss = {n: sum(not x[n][0] for x in F) for n in FEAT}
            weak = sum(1 for x in F for n in FEAT if not x[n][0] and x[n][1] <= 10)
            far = sum(1 for x in F for n in FEAT if not x[n][0] and x[n][1] > 10)
            print(f"  {lab:11s} {k} shots: found {np.mean([sum(x[n][0] for n in FEAT) for x in F]):.1f}; missed {miss}; "
                  f"located but weak {weak}, not located {far}")


def check3():
    print("Check 3: design rounds of the adaptive batch runs (3 starts each)")
    for k in SHOTS:
        imp, mv, mx, h0, h1 = [], [], [], [], []
        for s in STARTS:
            rr = json.loads((INV / ada(k, s) / "settings.json").read_text())["rounds"]
            for r in rr[1:]:
                imp.append((r["valid_start"] - r["valid_best"]) / r["valid_start"]); mv.append(r["move_mm_median"])
                mx.append(r["move_mm_max"])
            h0.append(rr[0]["min_h_mm"]); h1.append(rr[1]["min_h_mm"])
        print(f"  {k} shots: criterion improvement per round {100 * np.mean(imp):.0f} % ({100 * min(imp):.0f}-"
              f"{100 * max(imp):.0f}), median move {np.mean(mv):.1f} mm (max {max(mx):.1f}); intermediate model min h "
              f"after round 0 / 1: {np.mean(h0):.1f} / {np.mean(h1):.1f} mm")


if __name__ == "__main__":
    check1(); check2(); check3()
