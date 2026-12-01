#!/usr/bin/env python3
"""A first look at other texture descriptors read like the features (Discussion of the article): first-order
statistics, autocorrelation, co-occurrence homogeneity and entropy, short- and long-run emphasis, Gabor, wavelet
and local binary patterns on the Scroll 1 tiles (7.91 um).  Each descriptor volume is read as the mean of its three
strongest layers (top), and as the share of values above the layer's 97th (hi) or below its 3rd (lo) percentile
with the depth weight of features.py; all maps pooled.  Per read: AUC, and the correlation with the SPEX map.

The descriptor volumes are not computed by this repository: the script needs the module full_segment_all10
(tile_features, levels_needed) of the descriptor code of our earlier texture study on the Python path, given as
DESCRIPTOR_CODE=<folder>.

  DESCRIPTOR_CODE=<folder> python other_descriptors.py  ->  results/other_descriptors.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import features as SX

FEATS = ("fos", "acf", "hom", "ent", "sre", "lre", "gab", "wav", "lbp")


def descriptor_volumes(v):
    sys.path.insert(0, os.environ["DESCRIPTOR_CODE"])
    import full_segment_all10 as F
    edges = {lv: np.quantile(v[:, ::4, ::4].ravel(), np.linspace(0, 1, lv + 1)[1:-1]) for lv in sorted(set(F.levels_needed().values()))}
    return {k: np.nan_to_num(np.asarray(f, np.float32)) for k, f in F.tile_features(v, edges, FEATS)}


def job(a):
    case, tile = a
    v8 = SX.load("79", case, tile)[0]; v, ink, sup, ok, p, k05, lo, hi = SX.setup("79", case, tile)
    w = SX.depth_weights(k05, v.shape[0], p["dz"]); den = np.maximum(w.sum(0), 1e-6)
    spex = SX.maps(v, p["px"], p["dz"], ("spex",))["spex"]; out = {"case": case, "tile": tile}
    pct = lambda f, q: np.array([np.percentile(y[x > 0], q) if (x > 0).sum() > 1000 else (np.inf if q > 50 else -np.inf) for y, x in zip(f, v)], np.float32)[:, None, None]
    for k, f in descriptor_volumes(v8).items():
        reads = {"top": np.sort(f, 0)[-3:].mean(0), "hi": ((f > pct(f, SX.Q)) * w).sum(0) / den, "lo": ((f < pct(f, 100 - SX.Q)) * w).sum(0) / den}
        for rd, m in reads.items():
            m = SX.pool(m, p); out[f"{k}.{rd}"] = {"auc": SX.auc(m[ok], ink[ok]), "r": float(np.corrcoef(m[sup], spex[sup])[0, 1])}
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("DC_WORKERS", "4"))) as ex:
        res = list(ex.map(job, SX.tiles()))
    summ = {k: {s: float(np.nanmean([r[k][s] for r in res])) for s in ("auc", "r")} for k in res[0] if "." in k}
    (SX.REPO / "results" / "other_descriptors.json").write_text(json.dumps({"summary": summ, "tiles": res}, indent=1))
    print(f"{'descriptor.read':<16}{'AUC':>7}{'r with SPEX':>13}")
    for k, s in summ.items():
        print(f"{k:<16}{s['auc']:7.3f}{s['r']:13.2f}")
