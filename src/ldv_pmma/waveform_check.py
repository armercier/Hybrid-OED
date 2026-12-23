"""Waveform check for the paper: LDV data vs Mindlin plate vs Salvus 3-D, on the pristine and the defect scan.

Every model gives one Green's-function set per source (Ricker 45 kHz at 30 us, the Mindlin convention; Salvus traces,
Ricker centred at t = 0, are read at t - 30 us), and goes through the same joint least-squares source-signature fit of
its scan (file 1 = S1, file k = S1 + Sk, 15-90 kHz band on the predictions), so the misfits are directly comparable.
  pristine scan (Calib, window 450-800 us): Mindlin calibrated on it (calib_pristine.json), Salvus 'pristine'
  defect scan (ThicknessInversion, blind background calib_blind.json, no-surface points excluded):
      Mindlin pristine plate, Mindlin as built (holes as thinning on the 3 mm grid, D3 at h_min, cube as rigid body),
      Mindlin blind full-scan inversion (v3), Salvus as built ('asbuilt')

Misfit (15 Dec, harmonised with the laboratory inversion, invert_defect_scan.Inversion.misfits; no TV term):
    L = (1/S) sum_s  sum_{r,t} w_sr (d_sim - d_obs)^2 / sum_{r,t} w_sr d_obs^2
i.e. the mean over the S = 4 source configurations of the per-configuration ratios. Same 30 us end taper on data and
predictions on both plates (until 15 Dec: pooled ratio over all configurations, and no taper on the pristine plate).
Two evaluation domains, each with the source filters fitted on the same recordings as the misfit:
  'common'   : usable recordings where both Mindlin and Salvus exist (Salvus has no trace at 13 defect-scan points);
               used for the model comparison (Fig. 3, Sec. 5)
  'inversion': the recordings of the laboratory inversion (Mindlin models only); reproduces its reported misfit.
'diagnostics' in misfits.json separates the effects of aggregation, taper and Salvus mask.
GPU (JAX); run after salvus_asbuilt.py. HYBRID_OED_REPO overrides the repository root (run from a copy).

Usage:  XLA_PYTHON_CLIENT_PREALLOCATE=false python src/ldv_pmma/waveform_check.py
Output: ldv_pmma_results/waveform_check/{waveform_check.npz, misfits.json}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("HYBRID_OED_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO / "src" / "ldv_pmma"))
import jax.numpy as jnp  # noqa: E402

from calibrate_pristine import KS, Calib  # noqa: E402
from invert_defect_scan import TAPER, T_WIN  # noqa: E402
from invert_thickness import ThicknessInversion  # noqa: E402

OUT = Path(os.environ.get("WAVEFORM_CHECK_OUT", REPO / "ldv_pmma_results" / "waveform_check"))
SAL = REPO / "ldv_pmma_results" / "salvus_asbuilt"
T0 = 30e-6


def salvus_syns(cfg, t_rel, Ru_mm):
    d = np.load(SAL / f"traces_{cfg}.npz")
    R = d["R_scanner"]
    idx = {tuple(np.round(p, 3)): i for i, p in enumerate(R)}
    j = np.array([idx.get(tuple(np.round(p, 3)), -1) for p in Ru_mm])
    out = []
    for k in KS:
        v = d[f"vz_S{k}"]
        tr = np.stack([np.interp(t_rel - T0, d["t"], v[:, i]) if i >= 0 else np.zeros(len(t_rel)) for i in j], 1)
        out.append(tr)
    return out, j >= 0


def taper_of(t_abs):
    w = np.clip((T_WIN[1] - t_abs) / TAPER, 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * w))[:, None]


def predict(syns, obs, m, H2, nf, taper):
    """Inversion.predict in float64: joint least-squares source filters fitted on the recordings with weight m."""
    nt = obs[1].shape[0]
    G = [np.fft.rfft(taper * np.asarray(g, np.float64), nf, axis=0) * H2 for g in syns]
    Ob = {k: np.fft.rfft(obs[k], nf, axis=0) for k in KS}
    nfr = G[0].shape[0]
    AhA = np.zeros((nfr, 4, 4), complex); Aho = np.zeros((nfr, 4), complex)
    for k in KS:
        cols = [0] if k == 1 else [0, k - 1]
        for a in cols:
            Aho[:, a] += np.sum(m[k] * G[a].conj() * Ob[k], 1)
            for b in cols:
                AhA[:, a, b] += np.sum(m[k] * G[a].conj() * G[b], 1)
    eps = 1e-4 * np.max(np.abs(AhA), axis=(1, 2))[:, None, None] * np.eye(4) + 1e-30 * np.eye(4)
    F = np.linalg.solve(AhA + eps, Aho[..., None])[..., 0]
    return {k: np.fft.irfft(F[:, 0:1] * G[0] + (0 if k == 1 else F[:, k - 1:k] * G[k - 1]), nf, axis=0)[:nt] for k in KS}


def misfit(pred, obs, m):
    """Mean over configurations of the per-configuration normalised misfit (the inversion's L_data); also the pooled ratio."""
    r = {k: float(np.sum(m[k] * (pred[k] - obs[k]) ** 2)) for k in KS}
    o = {k: float(np.sum(m[k] * obs[k] ** 2)) for k in KS}
    per = {f"ex{k}": r[k] / o[k] for k in KS}
    return dict(total=float(np.mean(list(per.values()))), per_file=per, pooled=sum(r.values()) / sum(o.values()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, mis, diag = {}, {}, {}

    # ---------- pristine scan
    c = Calib("pristine", T_WIN)
    tp = taper_of(c.t_abs)
    cal = json.loads((REPO / "ldv_pmma_results" / "calib" / "calib_pristine.json").read_text())
    src = np.array([cal["sources_mm"][f"S{k}"] for k in KS]) * 1e-3
    G = {"mindlin": c.simulate(cal["velocity_scale"], cal["Q"], src)}
    G["salvus"], ok = salvus_syns("pristine", c.t, c.Ru * 1e3)
    obs = {k: c.obs[k] * tp for k in KS}
    m = {k: c.m[k][None, :] * ok[None, :] for k in KS}
    one = np.ones_like(tp)
    for name, g in G.items():
        pred = predict(g, obs, m, c.H2, c.nf, tp)
        mis[f"pristine/{name}"] = dict(common=misfit(pred, obs, m))
        for k in KS:
            res[f"pristine_{name}_ex{k}"] = pred[k].astype(np.float32)
        # old settings: no taper, pooled
        pu = predict(g, c.obs, m, c.H2, c.nf, one)
        diag[f"pristine/{name}"] = dict(no_taper=misfit(pu, c.obs, m))
    for k in KS:
        res[f"pristine_data_ex{k}"] = obs[k].astype(np.float32); res[f"pristine_mask_ex{k}"] = m[k][0]
    res["pristine_R"], res["pristine_t"] = c.Ru * 1e3, c.t_abs
    diag["pristine_points"] = dict(salvus_missing=int((~ok).sum()), usable={f"ex{k}": int(c.m[k].sum()) for k in KS},
                                   common={f"ex{k}": int(m[k].sum()) for k in KS})
    print("pristine", {k: round(v["common"]["total"], 4) for k, v in mis.items()}, flush=True)

    # ---------- defect scan
    bg = REPO / "ldv_pmma_results" / "calib" / "calib_blind.json"
    inv = ThicknessInversion(background=bg, cube=False, nosurface=True)
    ic = inv.c
    tp = np.asarray(inv.taper, np.float64)
    obs = {k: np.asarray(inv.obs[k], np.float64) for k in KS}          # already tapered
    sal, ok = salvus_syns("asbuilt", ic.t, ic.Ru * 1e3)
    m_inv = {k: np.asarray(inv.m[k], np.float64) for k in KS}
    m_com = {k: m_inv[k] * ok[None, :] for k in KS}
    H2 = np.asarray(inv.H2, np.float64)
    nm = inv.Xc.shape
    m0 = jnp.zeros((1, *nm), jnp.float32)
    hmin, H = inv.hmin * 1e3, 10.0
    hb = np.full(nm, H)
    X, Y = inv.Xc * 1e3, inv.Yc * 1e3
    for n, d in inv.geo["scatter"]["defects"].items():
        if n.startswith("D"):
            r = np.hypot(X - d["x"], Y - d["y"]) <= d["diameter_mm"] / 2 + 1.5      # control cells touching the hole
            hb[r] = max(H - d["depth_mm"], hmin + 1e-3)
    m_built = jnp.asarray(np.log((hb - hmin) / (H - hmin)), jnp.float32)[None]
    v3 = jnp.asarray(np.load(REPO / "ldv_pmma_results" / "inversion" / "v3" / "result.npz")["m"], jnp.float32)
    inv_cube = ThicknessInversion(background=bg, cube=True, nosurface=True)
    syn = {"mindlin_pristine": [np.asarray(g) for g in inv.sims(m0)],
           "mindlin_asbuilt": [np.asarray(g) for g in inv_cube.sims(m_built)],
           "mindlin_v3": [np.asarray(g) for g in inv.sims(v3)],
           "salvus": sal}
    for name, g in syn.items():
        p = predict(g, obs, m_com, H2, ic.nf, tp)
        mis[f"defect/{name}"] = dict(common=misfit(p, obs, m_com))
        for k in KS:
            res[f"defect_{name}_ex{k}"] = p[k].astype(np.float32)
        if name != "salvus":
            pi = predict(g, obs, m_inv, H2, ic.nf, tp)
            mis[f"defect/{name}"]["inversion"] = misfit(pi, obs, m_inv)
            # old waveform_check: filters fitted on the inversion recordings, misfit on the common ones
            diag[f"defect/{name}"] = dict(fit_inversion_eval_common=misfit(pi, obs, m_com))
            # share of the residual energy at the points without a Salvus trace
            miss = {k: m_inv[k] * (~ok)[None, :] for k in KS}
            diag[f"defect/{name}"]["missing_points_residual_share"] = {
                f"ex{k}": float(np.sum(miss[k] * (pi[k] - obs[k]) ** 2) / np.sum(m_inv[k] * (pi[k] - obs[k]) ** 2)) for k in KS}
    for k in KS:
        res[f"defect_data_ex{k}"] = obs[k].astype(np.float32); res[f"defect_mask_ex{k}"] = m_com[k][0]
    res["defect_R"], res["defect_t"] = ic.Ru * 1e3, ic.t_abs
    diag["defect_points"] = dict(salvus_missing=int((~ok).sum()),
                                 salvus_missing_usable={f"ex{k}": int((m_inv[k][0] * ~ok).sum()) for k in KS},
                                 inversion={f"ex{k}": int(m_inv[k].sum()) for k in KS},
                                 common={f"ex{k}": int(m_com[k].sum()) for k in KS},
                                 missing_R_mm=(ic.Ru[~ok] * 1e3).round(1).tolist())
    print("defect", {k: {d: round(v[d]["total"], 4) for d in v} for k, v in mis.items() if k.startswith("defect")}, flush=True)
    np.savez_compressed(OUT / "waveform_check.npz", **res)
    for k, v in mis.items():          # 'total' and 'per_file' at the top level: the common domain (read by the figure)
        v.update(total=v["common"]["total"], per_file=v["common"]["per_file"])
    (OUT / "misfits.json").write_text(json.dumps(dict(**mis, diagnostics=diag), indent=1))
    print(json.dumps(diag, indent=1)[:4000])


if __name__ == "__main__":
    main()
