#!/usr/bin/env python3
"""One depth per tile in place of the face: the exceedance events of SPEX and GREX weighted by a normal prior
centred on the peak layer of the tile (the layer with the highest mean intensity), limited to the bracket around
the peak in which the mean intensity falls monotonically.  Scroll 1 tiles, 7.91 um.

  python depth_prior.py  ->  results/depth_prior.json
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import features as SX

SIGMAS = (2, 4, 8, 15)            # width of the prior, layers


def global_prior(v, sup, sigma):
    D = v.shape[0]; mu = np.array([x[sup].mean() for x in v]); l0 = int(mu.argmax()); zL = zR = l0
    while zL > 0 and mu[zL - 1] <= mu[zL]:
        zL -= 1
    while zR < D - 1 and mu[zR + 1] <= mu[zR]:
        zR += 1
    z = np.arange(D)
    return (np.exp(-((z - l0) ** 2) / (2 * sigma ** 2)) * ((z >= zL) & (z <= zR))).astype(np.float32), l0


def job(a):
    case, tile = a
    v, ink, sup, ok, p, k05, lo, hi = SX.setup("79", case, tile); ops = SX.operators(p)
    W = {s: global_prior(v, sup, s) for s in SIGMAS}
    out = {"case": case, "tile": tile, "peak_minus_face": float(W[SIGMAS[0]][1] - np.median(k05[sup]))}
    for kind in ("spex", "grex"):
        E = np.stack([SX.exceed(ops[kind](x), x) for x in v]).astype(np.float32)
        for s, (w, _) in W.items():
            m = SX.pool((E * w[:, None, None]).sum(0) / max(w.sum(), 1e-6), p)
            out[f"{kind}|global normal at the tile peak, sigma {s} layers"] = SX.auc(m[ok], ink[ok])
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("DC_WORKERS", "4"))) as ex:
        res = list(ex.map(job, SX.tiles()))
    (SX.REPO / "results" / "depth_prior.json").write_text(json.dumps(res, indent=1))
    print("tile peak layer minus face, median over tiles:", np.median([r["peak_minus_face"] for r in res]), "layers")
    print(f"{'width of the prior':24}{'SPEX':>8}{'GREX':>8}")
    for s in SIGMAS:
        k = f"global normal at the tile peak, sigma {s} layers"
        print(f"{str(s) + ' layers':24}{np.mean([r['spex|' + k] for r in res]):8.3f}{np.mean([r['grex|' + k] for r in res]):8.3f}")
