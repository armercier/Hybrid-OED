"""Export the Figure 1 output panel from the four-shot ad_j30a replay."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "src" / "ldv_pmma"))

from paper_style import THICK_CMAP
from score_inversions import PREP, thickness


def main():
    h, x, y, settings = thickness("ad_j30a")
    x, y = 1e3 * x[:, 0], 1e3 * y[0, :]
    dx, dy = np.diff(x)[0], np.diff(y)[0]
    extent = (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2)
    paths = settings["trajectory"]
    positions = np.array([paths[0]["start_mm"]] + [round_["designed_mm"] for round_ in paths[1:]])
    features = json.loads((PREP / "geometry.json").read_text())["scatter"]["defects"]

    plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif"})
    width = 32.5 / 25.4
    aspect = (extent[3] - extent[2]) / (extent[1] - extent[0])
    fig = plt.figure(figsize=(width, width * aspect))
    ax = fig.add_axes((0, 0, 1, 1))
    norm = TwoSlopeNorm(vmin=4, vcenter=10, vmax=16)
    ax.imshow(h.T, origin="lower", extent=extent, cmap=THICK_CMAP, norm=norm, interpolation="nearest")
    for path in positions.transpose(1, 0, 2):
        ax.plot(*path.T, color="#575A5E", alpha=0.66, lw=0.34, zorder=2)
        ax.scatter(*path[0], s=2.8, facecolors="white", edgecolors="#575A5E", lw=0.3, zorder=3)
        ax.scatter(*path[-1], s=2.5, color="#575A5E", lw=0, zorder=3)

    offsets = {"D1": (4, 4), "D2": (4, 4), "D3": (4, 4), "D4": (4, -6), "M1": (4, -6)}
    for name, feature in features.items():
        center = (feature["x"], feature["y"])
        ax.add_patch(Circle(center, 8, fill=False, edgecolor="white", lw=1.05, zorder=4))
        ax.add_patch(Circle(center, 8, fill=False, edgecolor="#202B38", lw=0.55, zorder=5))
        ax.annotate(name, center, xytext=offsets[name], textcoords="offset points",
                    ha="left", va="center", fontsize=7, fontweight="bold", color="#182332", zorder=6,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 0.4})
    ax.set(xlim=extent[:2], ylim=extent[2:])
    ax.set_axis_off()
    fig.savefig(HERE / "final-model-labelled.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
