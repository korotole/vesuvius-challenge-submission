#!/usr/bin/env python3
"""Checks on the 80 Scroll 1 tiles (7.91 um).

  python checks.py maps      from the stored maps (tiles.py base):
      interval   mean per-tile AUC with a bootstrap interval, resampling the segments and then their tiles
      erosion    stroke interiors: AUC of ink eroded by 0 - 190 um against papyrus at least 127 um from ink
      null       99 labels shifted inside the tile by 1 - 2 mm (wrap-around, seed fixed per tile): Monte Carlo
                 p = (1 + #{shifted >= true}) / 100
      paired     differences between features per segment
  python checks.py surface   from the tile volumes: SPEX with the depth weight centred on the face of each column
                             (no smoothing) and on faces smoothed over 0.2, 0.45 (article) and 1 mm
Output: results/checks_maps.json, results/checks_surface.json
"""
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.ndimage as nd

import features as SX

PX = 7.91
FEATS = ("spex", "spex+", "spex-", "grex", "igrex", "lex", "grms")
PAIRS = (("spex", "grex"), ("spex", "lex"), ("spex+", "spex-"))
ERO, FAR, SHIFT, NSH = (0, 63, 127, 190), 127, (1000, 2000), 99
W = int(os.environ.get("DC_WORKERS", "4"))
RES = SX.REPO / "results"


def maps_job(a):
    case, tile = a
    z = np.load(SX.OUT / "tile_maps" / f"{case}__{tile}.npz"); ink, sup = z["lab"].astype(bool), z["sup"].astype(bool)
    ok = SX.scored(ink, sup, PX)
    din = nd.distance_transform_edt(ink) * PX; dout = nd.distance_transform_edt(~ink) * PX      # um to the label edge, inside / outside
    rng = np.random.default_rng(zlib.crc32((case + tile).encode()))
    shifts = [(int(round(d * np.sin(t))), int(round(d * np.cos(t)))) for d, t in zip(rng.uniform(*SHIFT, NSH) / PX, rng.uniform(0, 2 * np.pi, NSH))]
    out = {"case": case, "tile": tile}
    for m in FEATS:
        x = z[m].astype(np.float32); o = {"auc": SX.auc(x[ok], ink[ok]), "erosion": {}}
        for e in ERO:
            core, pap = sup & ink & (din > e), sup & ~ink & (dout >= FAR); mm = core | pap
            o["erosion"][str(e)] = {"auc": SX.auc(x[mm], ink[mm]) if core.sum() > 200 and pap.sum() > 200 else None,
                                    "ink_left": float(core.sum() / max((sup & ink).sum(), 1))}
        nl = []
        for dy, dx in shifts:
            i2, o2 = np.roll(ink, (dy, dx), (0, 1)), np.roll(ok, (dy, dx), (0, 1)) & sup
            if i2[o2].sum() > 200 and (~i2[o2]).sum() > 200:
                nl.append(SX.auc(x[o2], i2[o2]))
        nl = np.array(nl); o["null"] = {"n": len(nl), "mean": float(nl.mean()), "p": float((1 + (nl >= o["auc"]).sum()) / (len(nl) + 1))}
        out[m] = o
    return out


def maps():
    with ProcessPoolExecutor(W) as ex:
        res = list(ex.map(maps_job, SX.tiles()))
    segs = sorted({r["case"] for r in res}); nm = SX.NAME; rng = np.random.default_rng(0)
    summ = {"interval": {}, "erosion": {}, "null": {}, "paired": {}}
    for m in FEATS:
        a = {s: np.array([r[m]["auc"] for r in res if r["case"] == s]) for s in segs}
        boot = [np.mean([rng.choice(a[segs[i]], len(a[segs[i]])).mean() for i in rng.choice(len(segs), len(segs))]) for _ in range(5000)]
        summ["interval"][m] = {"auc": float(np.mean([r[m]["auc"] for r in res])), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                               "tiles_above_0.5": float(np.mean([r[m]["auc"] > 0.5 for r in res]))}
        summ["erosion"][m] = {k: {"auc": float(np.mean([r[m]["erosion"][k]["auc"] for r in res if r[m]["erosion"][k]["auc"] is not None])),
                                  "ink_left": float(np.mean([r[m]["erosion"][k]["ink_left"] for r in res]))} for k in res[0][m]["erosion"]}
        summ["null"][m] = {"mean": float(np.mean([r[m]["null"]["mean"] for r in res])), "p<=0.05": float(np.mean([r[m]["null"]["p"] <= 0.05 for r in res]))}
    sm = {m: np.array([np.mean([r[m]["auc"] for r in res if r["case"] == s]) for s in segs]) for m in FEATS}
    for a_, b_ in PAIRS:
        d = sm[a_] - sm[b_]; summ["paired"][f"{nm[a_]} - {nm[b_]}"] = {"mean": float(d.mean()), "segments_positive": int((d > 0).sum())}
    (RES / "checks_maps.json").write_text(json.dumps({"summary": summ, "tiles": res}, indent=1))
    for m in FEATS:
        s = summ["interval"][m]
        print(f"{nm[m]:6} {s['auc']:.3f}  interval {s['ci95'][0]:.2f}-{s['ci95'][1]:.2f}  tiles > 0.5 {s['tiles_above_0.5']:.2f}  shifted labels: p <= 0.05 on {summ['null'][m]['p<=0.05']:.2f} of the tiles")
    for m in ("spex", "grex"):
        print(f"erosion {nm[m]:5}" + "  ".join(f"{k} um: {v['auc']:.3f} [{v['ink_left']:.2f} of the ink]" for k, v in summ["erosion"][m].items()))
    for k, v in summ["paired"].items():
        print(f"{k:16} {v['mean']:+.3f}, positive in {v['segments_positive']}/8 segments")


def surface_job(a):
    case, tile = a
    v, ink, sup, ok, p, k05, lo, hi = SX.setup("79", case, tile); D = v.shape[0]; f = SX.operators(p)["spex"]
    E = np.stack([SX.exceed(f(x), x) for x in v]).astype(np.float32); down = SX.down_surface(v, p)

    def score(k):
        w = SX.depth_weights(k, D, p["dz"]); m = SX.pool((E * w).sum(0) / np.maximum(w.sum(0), 1e-6), p); return SX.auc(m[ok], ink[ok])
    out = {"case": case, "tile": tile, "per column": score(down), "0.45 mm (article)": score(k05)}
    for name, cell in (("0.2 mm", max(1, round(28 / PX))), ("1 mm", round(143 / PX))):
        out[name] = score(SX.smooth_down(down, cell, 7, lo, hi, D))
    return out


def surface():
    with ProcessPoolExecutor(W) as ex:
        res = list(ex.map(surface_job, SX.tiles()))
    (RES / "checks_surface.json").write_text(json.dumps(res, indent=1))
    for k in [k for k in res[0] if k not in ("case", "tile")]:
        print(f"  {k:20}{np.mean([r[k] for r in res]):.3f}")


if __name__ == "__main__":
    {"maps": maps, "surface": surface}[sys.argv[1]]()
