#!/usr/bin/env python3
"""Isotropy of the ink texture and the local contrast as a control: per layer the structure tensor
J = g_w * (grad I grad I^T) with a window of 160 um (its trace, major and minor eigenvalue, coherence) and the
local standard deviation in the same window.  Each read three ways: mean of the three strongest layers; mean over
the hard 32 um band at the face; the same pooled as the features.  Scroll 1 tiles, 7.91 um.

  python isotropy.py  ->  results/isotropy.json
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import features as SX

READS = ("top3", "face", "face+pool")


def layer(img, p):
    k0, k1, kw = SX._gk(p["sig"], 0), SX._gk(p["sig"], 1), SX._gk(p["win"], 0)
    w = lambda x: cv2.sepFilter2D(x, -1, kw, kw, borderType=SX.B)
    gy = cv2.sepFilter2D(img, -1, k0, k1, borderType=SX.B); gx = cv2.sepFilter2D(img, -1, k1, k0, borderType=SX.B)
    jxx, jyy, jxy = w(gx * gx), w(gy * gy), w(gx * gy); tr = jxx + jyy
    d = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2); mu = w(img)
    return {"trace": np.sqrt(tr), "major eigenvalue": np.sqrt((tr + d) / 2), "minor eigenvalue": np.sqrt(np.maximum((tr - d) / 2, 0)),
            "coherence": d / (tr + 1e-6), "local std": np.sqrt(np.maximum(w(img * img) - mu * mu, 1e-6))}


def job(a):
    case, tile = a
    v, ink, sup, ok, p, k05, lo, hi = SX.setup("79", case, tile); D = v.shape[0]; F = {}
    for L in range(D):
        for k, x in layer(v[L], p).items():
            F.setdefault(k, np.empty(v.shape, np.float32))[L] = x
    lay = np.arange(D)[:, None, None]; band = (lay >= k05 - lo) & (lay <= k05 + hi)
    out = {"case": case, "tile": tile}
    for k, f in F.items():
        face = (f * band).sum(0) / p["nb"]
        for rd, m in zip(READS, (np.sort(f, 0)[-3:].mean(0), face, SX.pool(face, p))):
            out[f"{k} | {rd}"] = SX.auc(m[ok], ink[ok])
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("DC_WORKERS", "4"))) as ex:
        res = list(ex.map(job, SX.tiles()))
    (SX.REPO / "results" / "isotropy.json").write_text(json.dumps(res, indent=1))
    print(f"{len(res)} tiles".ljust(22) + "".join(f"{x:>12}" for x in READS))
    for k in dict.fromkeys(k.split(" | ")[0] for k in res[0] if " | " in k):
        print(f"  {k:20}" + "".join(f"{np.mean([r[f'{k} | {rd}'] for r in res]):12.3f}" for rd in READS))
