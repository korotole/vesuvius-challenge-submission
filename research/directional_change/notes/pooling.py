#!/usr/bin/env python3
"""In-plane pooling of SPEX and GREX on the Scroll 1 tiles (7.91 um): side of the box against the standard
deviation of the Gaussian that follows it (article: 324 um, 95 um; 0 leaves a step out).

  python pooling.py  ->  results/pooling.json   (mean per-tile AUC per setting, and the per-tile values)
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import features as SX

KINDS = ("spex", "grex")
BOX_UM, GS_UM = (0, 63, 127, 190, 253, 324, 475, 641), (0, 47, 95, 190)


def pool(a, box_um, gs_um, px):
    """SX.pool with its sizes given in um."""
    a = a.astype(np.float32)
    if box_um:
        b = max(3, int(round(box_um / px)) | 1); a = cv2.blur(a, (b, b))
    return cv2.GaussianBlur(a, (0, 0), gs_um / px) if gs_um else a


def job(a):
    case, tile = a
    v, ink, sup, ok, p, k05, lo, hi = SX.setup("79", case, tile); ops = SX.operators(p)
    w = SX.depth_weights(k05, v.shape[0], p["dz"]); den = np.maximum(w.sum(0), 1e-6); out = {"case": case, "tile": tile}
    for kind in KINDS:
        base = sum(SX.exceed(ops[kind](x), x) * wl for x, wl in zip(v, w)) / den
        for b in BOX_UM:
            for g in GS_UM:
                if b or g:
                    out[f"{kind}|{b}|{g}"] = SX.auc(pool(base, b, g, p["px"])[ok], ink[ok])
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("DC_WORKERS", "4"))) as ex:
        res = list(ex.map(job, SX.tiles()))
    summ = {k: float(np.mean([r[k] for r in res])) for k in res[0] if "|" in k}
    (SX.REPO / "results" / "pooling.json").write_text(json.dumps({"summary": summ, "tiles": res}, indent=1))
    for kind in KINDS:
        print(f"\n{SX.NAME[kind]}: box (um) by Gaussian (um)   " + " ".join(f"{g:>6}" for g in GS_UM))
        for b in BOX_UM:
            print(f"   {b:5}                      " + " ".join(f"{summ[f'{kind}|{b}|{g}']:6.3f}" if b or g else "     -" for g in GS_UM))
