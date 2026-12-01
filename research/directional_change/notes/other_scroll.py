#!/usr/bin/env python3
"""The features and their sweeps on the human-labelled tiles of another scroll (Discussion of the article): three
tiles of PHerc. 0009B, segment 20250919125754 (data/tiles.json, fetched by scripts/fetch_tiles.py).  Per-tile AUC
with the settings of the article, and the sweeps of tiles.py (centre of the depth weight; size and percentile).

  python other_scroll.py  ->  results/other_scroll.json
"""
import json

import numpy as np

import features as SX
import tiles as ST

CASE = "PHerc0009B_20250919125754"

if __name__ == "__main__":
    tiles = sorted(d.name for d in (SX.TILES / CASE).iterdir() if (d / "vol79.npy").exists()); res = []
    for t in tiles:
        v, ink, sup, ok, p, k05, lo, hi = SX.setup("79", CASE, t); M = SX.features(v, 7.91, 7.91)
        res.append({"tile": t, "auc": {m: SX.auc(x[ok], ink[ok]) for m, x in M.items()},
                    "shift": {k: s["shift"] for k, s in ST.sweep_job((CASE, t)).items() if isinstance(s, dict)},
                    "size_percentile": {k: s for k, s in ST.pct_job(("79", CASE, t)).items() if "|" in k}})
    mean = lambda f: float(np.mean([f(r) for r in res]))
    summ = {"auc": {m: mean(lambda r: r["auc"][m]) for m in res[0]["auc"]},
            "shift": {k: {d: mean(lambda r: r["shift"][k][d]) for d in res[0]["shift"][k]} for k in res[0]["shift"]},
            "size_percentile": {k: mean(lambda r: r["size_percentile"][k]) for k in res[0]["size_percentile"]}}
    (SX.REPO / "results" / "other_scroll.json").write_text(json.dumps({"case": CASE, "summary": summ, "tiles": res}, indent=1))
    for r in res:
        print(r["tile"], "  ".join(f"{SX.NAME[m]} {a:.3f}" for m, a in r["auc"].items()))
    for k, s in summ["shift"].items():
        print(f"{SX.NAME[k]:6} best centre of the depth weight {max(s, key=s.get)} um ({max(s.values()):.3f})")
    for k in ST.SIZES:
        b = max((x for x in summ["size_percentile"] if x.startswith(k + "|")), key=summ["size_percentile"].get)
        print(f"{SX.NAME[k]:6} best size | percentile {b.split('|', 1)[1]} ({summ['size_percentile'][b]:.3f}), article setting {summ['size_percentile'][f'{k}|{ST.DEFAULT[k]:g}|{SX.Q}']:.3f}")
