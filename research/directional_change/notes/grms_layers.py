#!/usr/bin/env python3
"""How the strongest layers are combined for GRMS: mean of the k largest values of a column, the maximum, and the
best three adjacent layers.  Scroll 1 tiles, 7.91 um.

  python grms_layers.py  ->  results/grms_layers.json
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.ndimage as nd

import features as SX


def job(a):
    case, tile = a
    v, ink, sup, ok, p, k05, lo, hi = SX.setup("79", case, tile)
    G = np.stack([SX.G_layer(x, p) for x in v]); srt = np.sort(G, 0)
    M = {"top3 mean (article)": srt[-3:].mean(0), "max": srt[-1], "top2 mean": srt[-2:].mean(0), "top5 mean": srt[-5:].mean(0),
         "best 3 adjacent layers (mean)": nd.uniform_filter1d(G, 3, axis=0, mode="nearest").max(0)}
    return {"case": case, "tile": tile, **{k: SX.auc(m[ok], ink[ok]) for k, m in M.items()}}


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("DC_WORKERS", "4"))) as ex:
        res = list(ex.map(job, SX.tiles()))
    (SX.REPO / "results" / "grms_layers.json").write_text(json.dumps(res, indent=1))
    for k in [k for k in res[0] if k not in ("case", "tile")]:
        print(f"  {k:34}{np.mean([r[k] for r in res]):.3f}")
