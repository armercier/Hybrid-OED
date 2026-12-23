"""Salvus as-built mesh (salvus_asbuilt.build_mesh), read from the exported mesh: plan view of the element-size zones and
x-z cross-sections through D3, D1, M1 and the block of S1 (15 Dec, for discussion).

Usage:  ~/miniforge3/envs/hybridOED/bin/python src/ldv_pmma/plot_salvus_mesh.py
        (needs ldv_pmma_results/salvus_asbuilt/mesh/salvus_asbuilt_full.h5, exported from the Salvus project)
Output: reports/2026-11_mssp_paper/figures/FS_salvus_mesh.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Patch, Rectangle

REPO = Path(__file__).resolve().parents[2]
MESH = REPO / "ldv_pmma_results" / "salvus_asbuilt" / "mesh" / "salvus_asbuilt_full.h5"
OUT = REPO / "reports" / "2026-11_mssp_paper" / "figures"
PREP = REPO / "ldv_work" / "prepared"
COL = {1180.0: "#c9d6ea", 7600.0: "#e3b65c", 7850.0: "#7a7a7a"}          # PMMA, PZT, steel (by density)
NAME = {1180.0: "PMMA plate", 7600.0: "PZT block", 7850.0: "steel cube M1"}


def main():
    with h5py.File(MESH) as f:
        X = f["TOPOLOGY/coordinates"][:] * 1e3
        cells = f["TOPOLOGY/cells"][:]
        rho = f["MODEL/data"][:, 2, 0]
    P = X[cells]
    lo, hi = P.min(1), P.max(1)
    rho = np.round(rho, 0)

    # plate frame positions (as salvus_asbuilt.setup, asbuilt run)
    geo = json.loads((PREP / "geometry.json").read_text())
    d3 = geo["scatter"]["defects"]["D3"]
    off = np.array([d3["x"] - d3["u"], d3["y"] - d3["v"]]) - np.array([450.0, 418.0])
    feat = {n: (v["x"] - off[0], v["y"] - off[1], v) for n, v in geo["scatter"]["defects"].items()}
    st = json.loads((REPO / "ldv_pmma_results" / "inversion" / "v3" / "settings.json").read_text())   # = calib_blind sources
    src = np.array(st["sources_m"]) * 1e3 - off
    R = np.load(PREP / "scatter.npz")["R"] - off

    fig = plt.figure(figsize=(10.6, 6.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.5, 1], hspace=0.22, wspace=0.32, left=0.06, right=0.99, top=0.95, bottom=0.07)

    # (a) plan view: element size on the top plate layer
    ax = fig.add_subplot(gs[0, :2])
    top = np.isclose(lo[:, 2], 6.0)
    size = np.maximum(hi[top, 0] - lo[top, 0], hi[top, 1] - lo[top, 1])
    rects = [Rectangle((a, b), c - a, e - b) for a, b, c, e in zip(lo[top, 0], lo[top, 1], hi[top, 0], hi[top, 1])]
    cm = matplotlib.colors.ListedColormap(["#2b5d9b", "#7fa6d6", "#dfe7f2"])
    nm = matplotlib.colors.BoundaryNorm([0, 2.5, 4.5, 7], 3)
    pc = PatchCollection(rects, cmap=cm, norm=nm, lw=0)
    pc.set_array(size); ax.add_collection(pc)
    ax.add_patch(Rectangle(R.min(0), *(R.max(0) - R.min(0)), fill=False, ec="#d9534f", lw=1.0, ls="--"))
    ax.plot(*src.T, "s", ms=5, mfc="#e3b65c", mec="k", mew=0.6)
    for k, p in enumerate(src):
        ax.text(p[0] + 12, p[1] + 8, f"S{k + 1}", fontsize=7.5)
    for n, (x, y, v) in feat.items():
        ax.plot(x, y, "o" if n.startswith("D") else "s", ms=3, color="k")
    ax.set_xlim(0, 900); ax.set_ylim(0, 835); ax.set_aspect("equal")
    ax.set_xlabel("x (mm)", fontsize=8); ax.set_ylabel("y (mm)", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title("(a) Element size in the plate (largest side), plate frame", fontsize=9, loc="left")
    ax.legend(handles=[Patch(color=cm(0), label="2 mm"), Patch(color=cm(1), label="≈3 mm (or 2 × 3)"),
                       Patch(color=cm(2), label="6 mm (or 2 × 6, 3 × 6)"),
                       plt.Line2D([], [], color="#d9534f", ls="--", label="LDV scan area"),
                       plt.Line2D([], [], ls="", marker="s", mfc="#e3b65c", mec="k", label="PZT blocks")],
              fontsize=7, loc="upper left", framealpha=0.9)

    # (b) zoom of the grid around the scan area corner and S1
    ax = fig.add_subplot(gs[0, 2:])
    win = (400, 560, 200, 330)
    s = (hi[:, 0] > win[0]) & (lo[:, 0] < win[1]) & (hi[:, 1] > win[2]) & (lo[:, 1] < win[3])
    for zl, alpha in ((6.0, 1.0),):
        k = s & np.isclose(lo[:, 2], zl)
        ax.add_collection(PatchCollection([Rectangle((a, b), c - a, e - b) for a, b, c, e in
                                           zip(lo[k, 0], lo[k, 1], hi[k, 0], hi[k, 1])], fc="#c9d6ea", ec="#5a6f8f", lw=0.3))
    k = s & (rho == 7600.0)
    ax.add_collection(PatchCollection([Rectangle((a, b), c - a, e - b) for a, b, c, e in
                                       zip(lo[k, 0], lo[k, 1], hi[k, 0], hi[k, 1])], fc="#e3b65c", ec="k", lw=0.5, alpha=0.9))
    ax.add_patch(Rectangle(R.min(0), *(R.max(0) - R.min(0)), fill=False, ec="#d9534f", lw=1.0, ls="--"))
    ax.add_patch(Rectangle(src[0] - 5, 10, 10, fill=False, ec="k", lw=1.0))
    ax.set_xlim(win[0], win[1]); ax.set_ylim(win[2], win[3]); ax.set_aspect("equal")
    ax.set_xlabel("x (mm)", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title("(b) Zoom: grid lines, S1 block (orange cells; outline: true 10 mm)", fontsize=9, loc="left")

    # (c)-(f) x-z sections
    secs = [("(c) Through-hole D3", feat["D3"][:2], 16), ("(d) Blind hole D1", feat["D1"][:2], 16),
            ("(e) Steel cube M1", feat["M1"][:2], 16), ("(f) PZT block S1", src[0], 16)]
    for i, (tt, c, hw) in enumerate(secs):
        ax = fig.add_subplot(gs[1, i])
        k = (lo[:, 1] <= c[1]) & (hi[:, 1] > c[1]) & (hi[:, 0] > c[0] - hw) & (lo[:, 0] < c[0] + hw)
        for r_ in np.unique(rho[k]):
            kk = k & (rho == r_)
            ax.add_collection(PatchCollection([Rectangle((a - c[0], b), cc - a, e - b) for a, b, cc, e in
                                               zip(lo[kk, 0], lo[kk, 2], hi[kk, 0], hi[kk, 2])],
                                              fc=COL[r_], ec="#33415c", lw=0.5))
        for z in (0, 3, 6, 10):
            ax.axhline(z, color="#33415c", lw=0.3, ls=":", zorder=0)
        ax.set_xlim(-hw, hw); ax.set_ylim(-11, 14); ax.set_aspect("equal")
        ax.set_yticks([-10, -7, 0, 3, 6, 10]); ax.tick_params(labelsize=7)
        ax.set_xlabel("x from centre (mm)", fontsize=8)
        if i == 0:
            ax.set_ylabel("z (mm)", fontsize=8)
        ax.set_title(tt, fontsize=9, loc="left")
        ax.text(hw - 0.5, 10.6, "front face, LDV", ha="right", va="bottom", fontsize=6.5, color="#33415c")
    fig.legend(handles=[Patch(fc=COL[r], ec="#33415c", label=NAME[r]) for r in COL] +
               [Patch(fc="white", ec="#33415c", label="removed element (void)")],
               loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.005))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"FS_salvus_mesh.{ext}", dpi=300)
    print(OUT / "FS_salvus_mesh.png")


if __name__ == "__main__":
    main()
