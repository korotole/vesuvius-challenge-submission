#!/usr/bin/env python3
"""Ablation of the read on the 80 Scroll 1 tiles (7.91 um): every operator of the article under five reads.

  operators   CT intensity, white / black top-hat, morphological contrast, gradient magnitude, minor eigenvalue of
              the structure tensor, the 26 Laws masks (summed), windowed RMS gradient (the operator of GRMS)
  reads       mean of the output at the three strongest layers / with the depth weight of features.py;
              share of events (above the layer's percentile) over all layers / in the hard 32 um band at the face /
              with the depth weight (the read of the article)
All maps are pooled as in features.py.  Laws masks as in features.laws_events: volume averaged by 2 in-plane, box of
9 x 9 x 3 voxels per mask.

  python ablation.py        ->  results/ablation.json  (summary: mean per-tile AUC, and the per-tile values;
                                only the reads the article reports, see KEEP)
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import scipy.ndimage as nd

import features as SX

REPO = SX.REPO
OPS = {"intensity": None, "spex+": "spex+", "spex-": "spex-", "spex": "spex", "grex": "grex", "igrex": "igrex", "lex": None, "grms": None}
READS = ("mean.strongest", "mean.weight", "events.all", "events.band", "events.weight")
EV = READS[2:]
# reads the article reports (section "Design choices"); nothing else is stored
KEEP = {"intensity": READS, "spex": READS, "grex": READS, "lex": READS, "spex+": EV, "spex-": EV,
        "igrex": ("mean.weight",) + EV, "grms": EV}


def reads(A, E, wz, hard):
    """The five maps from an amplitude volume A and an event-share volume E of the same shape."""
    rd = lambda X, w: (X * w).sum(0) / np.maximum(np.broadcast_to(w, X.shape).sum(0), 1e-6)
    return {"mean.strongest": np.sort(A, 0)[-3:].mean(0), "mean.weight": rd(A, wz),
            "events.all": E.mean(0), "events.band": rd(E, hard), "events.weight": rd(E, wz)}


def job(a):
    case, tile = a
    v, ink, sup, ok, p, k05, lo, hi = SX.setup("79", case, tile); D, H, W = v.shape; ops = SX.operators(p)
    lay = np.arange(D, dtype=np.float32)[:, None, None]
    band = lambda k: ((lay >= k - lo) & (lay <= k + hi)).astype(np.float32)
    wz, hard = SX.depth_weights(k05, D, p["dz"]), band(k05)
    out = {"case": case, "tile": tile}
    for name, key in OPS.items():
        if name == "lex":
            continue
        f = ops[key] if key else (lambda x: x) if name == "intensity" else (lambda x: SX.G_layer(x, p))
        A = np.stack([f(x) for x in v]); E = np.stack([SX.exceed(y, x) for y, x in zip(A, v)]).astype(np.float32)
        out[name] = {k: SX.auc(SX.pool(m, p)[ok], ink[ok]) for k, m in reads(A, E, wz, hard).items() if k in KEEP[name]}
    S = SX.LAWS_AVG; vs = np.stack([cv2.resize(x, (W // S, H // S), interpolation=cv2.INTER_AREA) for x in v]); nz = vs > 0
    ks = k05[S // 2::S, S // 2::S][:vs.shape[1], :vs.shape[2]]; A = np.zeros_like(vs); E = np.zeros_like(vs)
    for mask, R in SX.laws_responses(vs):
        if mask == "LLL":
            continue
        R = np.abs(R).astype(np.float32)
        th = np.array([np.percentile(x[m], SX.Q) if m.sum() > 100 else np.inf for x, m in zip(R, nz)], np.float32)
        A += nd.uniform_filter(R, size=(3, 9, 9), mode="reflect")
        E += nd.uniform_filter((R > th[:, None, None]).astype(np.float32), size=(3, 9, 9), mode="reflect")
    up = lambda m: SX.pool(cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR), p)
    out["lex"] = {k: SX.auc(up(m)[ok], ink[ok]) for k, m in reads(A, E, SX.depth_weights(ks, D, p["dz"]), band(ks)).items() if k in KEEP["lex"]}
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("DC_WORKERS", "4"))) as ex:
        res = list(ex.map(job, SX.tiles()))
    summ = {o: {r: float(np.mean([x[o][r] for x in res])) for r in KEEP[o]} for o in OPS}
    # the last row must reproduce the features of the article
    ref = {r["case"] + r["tile"]: r for r in json.loads((REPO / "results" / "tiles.json").read_text()) if r["grid"] == "79"}
    for o, k in (("spex", "spex"), ("grex", "grex"), ("igrex", "igrex"), ("lex", "lex")):
        d = max(abs(x[o]["events.weight"] - ref[x["case"] + x["tile"]][k]["auc"]) for x in res)
        assert d < 2e-3, (o, d)
    (REPO / "results" / "ablation.json").write_text(json.dumps({"summary": summ, "tiles": res}, indent=1))
    for o in OPS:
        print(f"{o:10}" + "  ".join(f"{r} {v:.3f}" for r, v in summ[o].items()))
