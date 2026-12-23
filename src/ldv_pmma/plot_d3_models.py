"""The through-hole D3 in the two forward models (15 Dec, for discussion): Salvus 3-D mesh vs Mindlin thickness map.

(a) Salvus as built (salvus_asbuilt.build_mesh): hexahedra on the 2 mm grid lines, plate elements whose centroid lies within
    the 5 mm radius removed through all three layers -> a stepped void; top view of the 6-10 mm layer.
(b) Mindlin as built (waveform_check.py): thickness set on the 3 mm control grid (nodes within r + 1.5 mm at h_min = 1 mm),
    interpolated in log-thickness onto the 1 mm finite-difference grid -> a thin patch with ramped edges, not a void.
(c) Mindlin, reconstructed thickness map (full-scan inversion v3), same interpolation.
(d) Thickness along x through the planned D3 centre.
Scan points: kept in the inversion / excluded as no surface (calibrate_blind.no_surface); dashed circle: Salvus receiver
exclusion (6 mm). All positions relative to the planned D3 centre.

Usage:  ~/miniforge3/envs/hybridOED/bin/python src/ldv_pmma/plot_d3_models.py
        (needs ldv_pmma_results/salvus_asbuilt/mesh/salvus_asbuilt_D3_crop.h5, exported from the Salvus project)
Output: reports/2026-11_mssp_paper/figures/FS_d3_models.{pdf,png}
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import map_coordinates

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Rectangle

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "ldv_pmma"))
if not (REPO / "src" / "salvus_specimen" / "invert.py").exists():
    sys.modules["invert"] = types.SimpleNamespace(bilayer_ratios=None)
from calibrate_blind import no_surface  # noqa: E402
from paper_style import DATA, INK, MODEL_A, MODEL_B, MUTED, apply  # noqa: E402

PREP = REPO / "ldv_work" / "prepared"
MESH = REPO / "ldv_pmma_results" / "salvus_asbuilt" / "mesh" / "salvus_asbuilt_D3_crop.h5"
OUT = REPO / "reports" / "2026-11_mssp_paper" / "figures"
KS = (1, 2, 3, 4)
H, HMIN, SP, DX, MARGIN, SPONGE = 10.0, 1.0, 3.0, 1.0, 30.0, 60      # mm; as in invert_thickness / calibrate_pristine
W = 14.0                                                              # half-width of the maps (mm)


def mindlin_grids(geo, d):
    R = d["R"]
    use = np.any([~d[f"bad{k}"] for k in KS], 0)
    Ru = R[use]
    lo = Ru.min(0)
    nc = np.round((Ru.max(0) - lo) / SP).astype(int) + 1
    src0 = np.array([[geo["scatter"]["sources"][f"S{k}"]["x"], geo["scatter"]["sources"][f"S{k}"]["y"]] for k in KS])
    origin = np.minimum(Ru.min(0), src0.min(0)) - MARGIN - SPONGE * DX
    return lo, nc, origin


def h_on_fd(m, lo, origin, c, half=W + 4):
    """Thickness on the 1 mm FD nodes near c (scanner frame), as ThicknessInversion.fields."""
    i0 = np.ceil((c - half - origin) / DX); i1 = np.floor((c + half - origin) / DX)
    x = origin[0] + np.arange(i0[0], i1[0] + 1) * DX
    y = origin[1] + np.arange(i0[1], i1[1] + 1) * DX
    X, Y = np.meshgrid(x, y, indexing="ij")
    up = map_coordinates(m, [(X - lo[0]) / SP, (Y - lo[1]) / SP], order=1, mode="constant", cval=0.0)
    return x, y, HMIN + (H - HMIN) * np.exp(up)


def main():
    apply()
    geo = json.loads((PREP / "geometry.json").read_text())
    d = np.load(PREP / "scatter.npz")
    D3 = geo["scatter"]["defects"]["D3"]
    c = np.array([D3["x"], D3["y"]]); rad = D3["diameter_mm"] / 2
    lo, nc, origin = mindlin_grids(geo, d)
    Xc, Yc = np.meshgrid(lo[0] + np.arange(nc[0]) * SP, lo[1] + np.arange(nc[1]) * SP, indexing="ij")

    # Mindlin as built: control nodes touching the hole at h_min (+1 um), as waveform_check.py
    hb = np.full(nc, H)
    for n, g in geo["scatter"]["defects"].items():
        if n.startswith("D"):
            hb[np.hypot(Xc - g["x"], Yc - g["y"]) <= g["diameter_mm"] / 2 + 1.5] = max(H - g["depth_mm"], HMIN + 1e-3)
    m_built = np.log((hb - HMIN) / (H - HMIN))
    m_v3 = np.load(REPO / "ldv_pmma_results" / "inversion" / "v3" / "result.npz")["m"][0]
    x, y, h_built = h_on_fd(m_built, lo, origin, c)
    _, _, h_v3 = h_on_fd(m_v3, lo, origin, c)
    ctrl = (np.abs(Xc - c[0]) <= W) & (np.abs(Yc - c[1]) <= W)

    # Salvus mesh: plate elements of the crop (plate frame, D3 planned at (450, 405))
    with h5py.File(MESH) as f:
        C = f["MODEL/coordinates"][:] * 1e3
    elo, ehi = C.min(1), C.max(1)
    cs = np.array([450.0, 405.0])
    top = np.isclose(elo[:, 2], 6.0)
    # full 2 mm grid lines in the window -> cells without an element are the void
    gx = np.unique(np.round(np.r_[elo[top, 0], ehi[top, 0]], 3)); gy = np.unique(np.round(np.r_[elo[top, 1], ehi[top, 1]], 3))
    have = {(round(a, 3), round(b, 3)) for a, b in elo[top, :2]}

    # scan points near D3
    ns, _ = no_surface(d)
    bad = np.any([d[f"bad{k}"] for k in KS], 0)
    R = d["R"]
    near = np.max(np.abs(R - c), 1) <= W
    P = R - c

    fig = plt.figure(figsize=(10.4, 3.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25], wspace=0.28, left=0.065, right=0.99, top=0.80, bottom=0.14)
    axs = [fig.add_subplot(gs[i]) for i in range(4)]
    cmap = plt.get_cmap("Greys_r").copy()
    norm = matplotlib.colors.Normalize(0, H)

    # (a) Salvus
    ax = axs[0]
    rects, cols = [], []
    for a, b in zip(gx[:-1], gx[1:]):
        for e, f_ in zip(gy[:-1], gy[1:]):
            if max(abs(a - cs[0]), abs(b - cs[0])) > W + 2 or max(abs(e - cs[1]), abs(f_ - cs[1])) > W + 2:
                continue
            solid = (round(a, 3), round(e, 3)) in have
            rects.append(Rectangle((a - cs[0], e - cs[1]), b - a, f_ - e)); cols.append(H if solid else 0.0)
    pc = PatchCollection(rects, cmap=cmap, norm=norm, edgecolor="#9a9a9a", lw=0.4)
    pc.set_array(np.array(cols)); ax.add_collection(pc)
    ax.set_title("(a) Salvus 3-D mesh\nelements removed (void)", fontsize=8.5, loc="left")

    # (b), (c) Mindlin
    for ax, h, tt in ((axs[1], h_built, "(b) Mindlin, as built\nthickness on the 1 mm grid"),
                      (axs[2], h_v3, "(c) Mindlin, reconstructed\nthickness map (full scan)")):
        im = ax.imshow(h.T, origin="lower", extent=(x[0] - c[0] - 0.5, x[-1] - c[0] + 0.5, y[0] - c[1] - 0.5, y[-1] - c[1] + 0.5),
                       cmap=cmap, norm=norm, interpolation="nearest")
        ax.plot(Xc[ctrl] - c[0], Yc[ctrl] - c[1], "+", color=MODEL_B, ms=4, mew=0.7, zorder=4)
        ax.set_title(tt, fontsize=8.5, loc="left")
    for ax in axs[:3]:
        ax.add_patch(Circle((0, 0), rad, fill=False, ec="#d9534f", lw=1.2, ls="-", zorder=5))
        ax.add_patch(Circle((0, 0), 6.0, fill=False, ec=MODEL_B, lw=0.8, ls="--", zorder=5))
        k = near & ~bad
        ax.plot(*P[k & ~ns].T, "o", ms=3.2, mfc="white", mec=INK, mew=0.8, zorder=6, ls="")
        ax.plot(*P[k & ns].T, "x", ms=3.6, color=INK, mew=0.9, zorder=6, ls="")
        ax.set_xlim(-W, W); ax.set_ylim(-W, W); ax.set_aspect("equal")
        ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10]); ax.tick_params(labelsize=7)
        ax.set_xlabel("x from D3 centre (mm)", fontsize=7.5)
    axs[0].set_ylabel("y from D3 centre (mm)", fontsize=7.5)
    cb = fig.colorbar(im, ax=axs[:3], orientation="horizontal", fraction=0.04, pad=0.2, aspect=50, shrink=0.5, anchor=(0.5, 0))
    cb.set_label("thickness (mm)", fontsize=7.5); cb.ax.tick_params(labelsize=7)

    # (d) profile along x through the centre
    ax = axs[3]
    jy = np.argmin(np.abs(y - c[1]))
    xs = np.linspace(-W, W, 2001)
    row = [(a - cs[0], b - cs[0], (round(a, 3), round(e, 3)) in have) for a, b in zip(gx[:-1], gx[1:])
           for e, f_ in zip(gy[:-1], gy[1:]) if e - cs[1] <= 0 < f_ - cs[1]]
    hs = np.full_like(xs, H)
    for a, b, solid in row:
        hs[(xs >= a) & (xs < b)] = H if solid else 0.0
    ax.axvspan(-rad, rad, color="#d9534f", alpha=0.08, lw=0)
    ax.plot(xs, hs, color=MODEL_B, lw=1.6, label="Salvus mesh (void)")
    ax.plot(x - c[0], h_built[:, jy], color=MODEL_A, lw=1.4, ls="--", marker="s", ms=2.2, label="Mindlin, as built")
    ax.plot(x - c[0], h_v3[:, jy], color=DATA, lw=1.2, marker="o", ms=2.2, mfc="white", label="Mindlin, reconstructed")
    ax.axhline(HMIN, color=MUTED, lw=0.6, ls=":"); ax.text(W - 0.3, HMIN + 0.25, "$h_{\\min}$", ha="right", fontsize=7, color=MUTED)
    ax.set_xlim(-W, W); ax.set_ylim(-0.4, 15.5); ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("x from D3 centre (mm), y = 0", fontsize=7.5); ax.set_ylabel("thickness (mm)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.set_title("(d) Thickness through the D3 centre", fontsize=8.5, loc="left")
    ax.legend(fontsize=6.8, frameon=False, loc="upper center", ncol=1, borderaxespad=0.2)
    hl = [plt.Line2D([], [], color="#d9534f", lw=1.2, label="D3, 10 mm through-hole"),
          plt.Line2D([], [], color=MODEL_B, lw=0.8, ls="--", label="Salvus receivers excluded (6 mm)"),
          plt.Line2D([], [], ls="", marker="+", color=MODEL_B, ms=5, label="Mindlin 3 mm control nodes"),
          plt.Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=4, label="scan point used in the inversion"),
          plt.Line2D([], [], ls="", marker="x", color=INK, ms=4, label="scan point excluded (no surface)")]
    fig.legend(handles=hl, loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.995))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"FS_d3_models.{ext}", dpi=300)
    print(OUT / "FS_d3_models.png")
    print("Salvus void cells in window:", sum(1 for v in cols if v == 0), "; Mindlin h at centre", h_built[np.argmin(np.abs(x - c[0])), jy].round(2),
          "; v3 min h near D3", h_v3.min().round(2))


if __name__ == "__main__":
    main()
