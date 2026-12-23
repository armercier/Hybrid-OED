"""How much do the source-signature filters change during the inversion? (30 Nov, local session, CPU.)

The inversion (invert_defect_scan.Inversion.predict) re-solves one complex filter per frequency and transducer at every
iteration (variable projection). The per-iteration filters were not saved, so this script recomputes them on the start
model (h = 10 mm everywhere) and on the final v3 model, with the v3 background (s, Q, sources from settings.json) and the
v3 data selection (no-surface points recomputed with the rule of calibrate_blind.no_surface, not written to disk).
It reports the change of the filters and the misfit of the final model with the start filters kept fixed.

Usage:  ~/miniforge3/envs/hybridOED/bin/python src/ldv_pmma/check_source_filter.py   (JAX; CPU is enough, a few minutes)
Output: stdout, reports/2026-11_mssp_paper/tables/T_source_filter.tex (appendix table)
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "ldv_pmma"))
import types  # noqa: E402

import jax.numpy as jnp  # noqa: E402

if not (REPO / "src" / "salvus_specimen" / "invert.py").exists():    # only on eegdevtest; used only by the "bilayer" PZT model
    sys.modules["invert"] = types.SimpleNamespace(bilayer_ratios=None)

from calibrate_blind import no_surface  # noqa: E402
from calibrate_pristine import KS  # noqa: E402
import invert_defect_scan  # noqa: E402
from invert_thickness import ThicknessInversion  # noqa: E402

V3 = REPO / "ldv_pmma_results" / "inversion" / "v3"


def filters(inv, syns):
    """Same least-squares solve as Inversion.predict, returning the filters F (nfreq, 4) and the prediction."""
    G = [np.asarray(jnp.fft.rfft(inv.taper * g, inv.c.nf, axis=0) * inv.H2) for g in syns]
    Ob = {k: np.asarray(jnp.fft.rfft(inv.obs[k], inv.c.nf, axis=0)) for k in KS}
    m = {k: np.asarray(inv.m[k]) for k in KS}
    nfr = G[0].shape[0]
    AhA = np.zeros((nfr, 4, 4), complex); Aho = np.zeros((nfr, 4), complex)
    for k in KS:
        cols = [0] if k == 1 else [0, k - 1]
        for a in cols:
            Aho[:, a] += np.sum(m[k] * G[a].conj() * Ob[k], 1)
            for b in cols:
                AhA[:, a, b] += np.sum(m[k] * G[a].conj() * G[b], 1)
    eps = 1e-4 * np.max(np.abs(AhA), axis=(1, 2))[:, None, None] * np.eye(4) + 1e-30 * np.eye(4)
    return np.linalg.solve(AhA + eps, Aho[..., None])[..., 0], G


def misfit(inv, F, G):
    out = []
    for k in KS:
        P = F[:, 0:1] * G[0] + (0 if k == 1 else F[:, k - 1:k] * G[k - 1])
        pred = np.fft.irfft(P, inv.c.nf, axis=0)[: len(inv.c.t)]
        m, o = np.asarray(inv.m[k]), np.asarray(inv.obs[k])
        out.append(float(np.sum(m * (pred - o) ** 2) / np.sum(m * o ** 2)))
    return np.array(out)


def main():
    st = json.loads((V3 / "settings.json").read_text())
    bg = dict(velocity_scale=st["s"], Q=st["Q"],
              sources_mm={f"S{k}": [1e3 * x for x in p] for k, p in zip(KS, st["sources_m"])})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(bg, f)
    invert_defect_scan.CAL = Path(f.name)      # the base class reads it first; ThicknessInversion then sets the v3 values
    inv = ThicknessInversion(hmin=st["hmin"] * 1e-3, background=f.name, cube=False, nosurface=False)
    ns, _ = no_surface(np.load(REPO / "ldv_work" / "prepared" / "scatter.npz"))
    keep = jnp.asarray(~ns[inv.c.use], jnp.float32)[None, :]
    inv.m = {k: inv.m[k] * keep for k in KS}
    inv.norm = {k: float(jnp.sum(inv.m[k] * inv.obs[k] ** 2)) for k in KS}
    print(f"no-surface points {int(ns.sum())}; band bins with weight > 0.5: {(np.asarray(inv.H2)[:, 0] > 0.5).sum()}")

    m_end = jnp.asarray(np.load(V3 / "result.npz")["m"], jnp.float32)
    res = {}
    for tag, m in (("start", jnp.zeros_like(m_end)), ("v3 end", m_end)):
        t0 = time.perf_counter()
        F, G = filters(inv, inv.sims(m))
        res[tag] = (F, G)
        print(f"{tag}: misfit per file {np.round(misfit(inv, F, G), 4)} ({time.perf_counter() - t0:.0f} s)", flush=True)

    (F0, G0), (F1, G1) = res["start"], res["v3 end"]
    f = inv.c.freqs[: F0.shape[0]]
    w = np.asarray(inv.H2)[:, 0]
    band = w > 0.5
    i40 = np.argmin(np.abs(f - 40e3))
    print("\nfilter change, start -> v3 end (band 15-90 kHz, weighted by the band-pass):")
    pm = lambda x, d=1: f"{x:+.{d}f}".replace("-", "$-$")
    rows = []
    for a in range(4):
        rel = np.sqrt(np.sum(w * np.abs(F1[:, a] - F0[:, a]) ** 2) / np.sum(w * np.abs(F0[:, a]) ** 2))
        amp = np.abs(F1[band, a]) / np.abs(F0[band, a]) - 1
        ph = np.degrees(np.angle(F1[band, a] / F0[band, a]))
        print(f"  S{a + 1}: relative change {100 * rel:.1f} %; amplitude {100 * np.median(amp):+.1f} % median "
              f"({100 * amp.min():+.1f} .. {100 * amp.max():+.1f}); phase {np.median(ph):+.1f} deg median "
              f"({ph.min():+.1f} .. {ph.max():+.1f}); at 40 kHz {100 * (abs(F1[i40, a] / F0[i40, a]) - 1):+.1f} %, "
              f"{np.degrees(np.angle(F1[i40, a] / F0[i40, a])):+.1f} deg")
        rows.append(f"S{a + 1} & {pm(100 * np.median(amp))} & {pm(100 * amp.min())} to {pm(100 * amp.max())} & "
                    f"{pm(np.median(ph))} & {pm(ph.min())} to {pm(ph.max())} & {pm(100 * (abs(F1[i40, a] / F0[i40, a]) - 1))} & "
                    f"{pm(np.degrees(np.angle(F1[i40, a] / F0[i40, a])))}\\\\")
    mf0, mf1 = misfit(inv, F0, G1), misfit(inv, F1, G1)
    print(f"\nfinal model, filters re-estimated: misfit {mf1.mean():.4f} {np.round(mf1, 4)}")
    print(f"final model, start filters kept:   misfit {mf0.mean():.4f} {np.round(mf0, 4)}")
    L = [r"\begin{tabular}{@{}l rr rr rr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{amplitude change (\%)} & \multicolumn{2}{c}{phase change (\textdegree)}"
         r" & \multicolumn{2}{c}{at 40\,kHz}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
         r"source & median & range & median & range & amplitude (\%) & phase (\textdegree)\\", r"\midrule", *rows,
         r"\midrule",
         rf"\multicolumn{{7}}{{@{{}}l}}{{misfit of the final model: filters re-estimated {mf1.mean():.4f}, start filters kept {mf0.mean():.4f}}}\\",
         r"\bottomrule", r"\end{tabular}"]
    out = REPO / "reports" / "2026-11_mssp_paper" / "tables" / "T_source_filter.tex"
    out.write_text("% generated by src/ldv_pmma/check_source_filter.py, do not edit\n" + "\n".join(L) + "\n")
    print(out)


if __name__ == "__main__":
    main()
