#!/usr/bin/env python3
"""The features of the article on whole segments at 7.91 um, full resolution: SPEX, SPEX+ / SPEX-, GREX, IGREX, LEX,
GRMS, and the mean and maximum of the intensity over depth.  Applied in blocks of 1024 px with a 128 px margin,
overlaps blended.  Scored against the community prediction (> 127) inside the segment mask eroded by 316 um.

  python segments.py <segment dir with vol.npy, mask.png, pred.png: scripts/prep_segment.py> [...]
                         [--out <dir>, default out/segments_spex] [--workers 12]
Output per segment in <out>/<name>/: <map>.png (full resolution, 1st-99th percentile inside the mask; LEX is
lex.png, GRMS grms.png), maxz.png, meanz.png, collage.png (all panels at 1/4 size), scores.json (AUC per
map, and <map>.mcc at the Otsu threshold of the saved map).  Maps whose PNG exists are not recomputed; their
scores are.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import features as SX

BLOCK, PAD, PX = 1024, 128, 7.91
OUT = SX.REPO / "out" / "segments_spex"
MAPS = ("maxz", "grms", "lex") + SX.OPS
TITLE = {"pred": "community prediction", "meanz": "mean over depth", "maxz": "max over depth", "spex": "SPEX (closing - opening)", "spex+": "SPEX+ (bright specks)",
         "spex-": "SPEX- (dark pockets)", "grex": "GREX (gradient exceedance)", "igrex": "IGREX (minor eigenvalue)",
         "lex": "LEX (Laws masks)", "grms": "GRMS (strongest layers)"}
PANELS = tuple(TITLE)                                                     # collage.png, in this order


def block(a):
    """Maps of one block with its margin, and the blending weight: a ramp over the 2 * PAD overlap with the
    neighbouring blocks (no ramp at the segment border), so block-wise thresholds leave no seams."""
    path, y0, x0, H, W, need = a
    ys, xs = max(0, y0 - PAD), max(0, x0 - PAD); ye, xe = min(H, y0 + BLOCK + PAD), min(W, x0 + BLOCK + PAD)
    ye -= (ye - ys) % 2; xe -= (xe - xs) % 2                        # even sides for the 2x averaging
    v = np.asarray(np.load(path, mmap_mode="r")[:, ys:ye, xs:xe]).astype(np.float32)
    if (v > 0).mean() < 0.001:
        return None

    def ramp(n, lo_open, hi_open):
        i = np.arange(n, dtype=np.float32)
        return np.minimum(i + 1 if lo_open else np.inf, n - i if hi_open else np.inf).clip(max=2 * PAD) / (2 * PAD)
    w = np.outer(ramp(ye - ys, ys > 0, ye < H), ramp(xe - xs, xs > 0, xe < W)).astype(np.float32)
    M = {"maxz": v.max(0), "grms": SX.grms(v, PX, PX), "lex": SX.lex(v, PX, PX), **SX.maps(v, PX, PX)}
    return ys, ye, xs, xe, w, {m: M[m].astype(np.float32) for m in need}


def mean_over_depth(d, o):
    """<o>/meanz.png: mean of the volume over depth, scaled to its 1st-99th percentile inside the mask."""
    vol = np.load(d / "vol.npy", mmap_mode="r"); H, W = vol.shape[1:]
    m = cv2.imread(str(d / "mask.png"), 0); mask = np.pad(m[:H, :W], ((0, H - min(H, m.shape[0])), (0, W - min(W, m.shape[1])))) > 0
    a = np.concatenate([vol[:, y:y + 2048].mean(0, dtype=np.float32) for y in range(0, H, 2048)])
    lo, hi = np.percentile(a[::4, ::4][mask[::4, ::4]], [1, 99])
    cv2.imwrite(str(o / "meanz.png"), np.where(mask, np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255, 0).astype(np.uint8))


def run(d, out, workers):
    name = d.name; o = out / name; tmp = o / "_tmp"
    need = tuple(m for m in MAPS if not (o / f"{m}.png").exists())
    D, H, W = np.load(d / "vol.npy", mmap_mode="r").shape
    fit = lambda a: np.pad(a[:H, :W], ((0, H - min(H, a.shape[0])), (0, W - min(W, a.shape[1]))))
    mask = fit(cv2.imread(str(d / "mask.png"), 0)) > 0
    pred = fit(cv2.imread(str(d / "pred.png"), 0))
    E = round(316 / PX)
    keep = cv2.erode(mask.astype(np.uint8), np.ones((2 * E + 1, 2 * E + 1), np.uint8)) > 0
    sub = (slice(None, None, 4), slice(None, None, 4))             # shortcut: AUC on every 4th pixel per axis (rank of 1e7 values); score all pixels if the 3rd decimal matters
    ks, gs = keep[sub], (pred > 127)[sub]
    res = json.loads((o / "scores.json").read_text()) if (o / "scores.json").exists() else {}
    res.update({"shape": [D, H, W], "ink_share": float(gs[ks].mean())})
    if need:
        tmp.mkdir(parents=True, exist_ok=True)
        acc = {m: np.lib.format.open_memmap(tmp / f"{m}.npy", "w+", np.float32, (H, W)) for m in need + ("_w",)}
        jobs = [(d / "vol.npy", y, x, H, W, need) for y in range(0, H, BLOCK) for x in range(0, W, BLOCK)]
        with ProcessPoolExecutor(workers) as ex:
            for i, r in enumerate(ex.map(block, jobs)):
                if r is not None:
                    ys, ye, xs, xe, w, M = r
                    acc["_w"][ys:ye, xs:xe] += w
                    for m in need:
                        acc[m][ys:ye, xs:xe] += w * M[m]
                if (i + 1) % 20 == 0:
                    print(f"  {name}: block {i + 1}/{len(jobs)} ({', '.join(need)})", flush=True)
        for m in need:
            a = acc[m]; u = np.zeros((H, W), np.uint8)
            for y in range(0, H, 2048):                             # strips keep the float copy small
                a[y:y + 2048] /= np.maximum(acc["_w"][y:y + 2048], 1e-6)
            if m != "maxz":
                res[m] = SX.auc(np.asarray(a[sub])[ks], gs[ks])
            lo, hi = np.percentile(a[sub][mask[sub]], [1, 99])
            for y in range(0, H, 2048):
                u[y:y + 2048] = np.where(mask[y:y + 2048], np.clip((a[y:y + 2048] - lo) / (hi - lo + 1e-9), 0, 1) * 255, 0)
            cv2.imwrite(str(o / f"{m}.png"), u); del u
        del acc
        for m in need + ("_w",):
            (tmp / f"{m}.npy").unlink()
        tmp.rmdir()
    for m in MAPS:
        if m != "maxz":
            u = cv2.imread(str(o / f"{m}.png"), 0)[sub][ks]
            res[m + ".mcc"] = SX.mcc(u > cv2.threshold(u.reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)[0], gs[ks])
    cv2.imwrite(str(o / "pred.png"), pred)
    if not (o / "meanz.png").exists():
        mean_over_depth(d, o)
    q = lambda a: cv2.resize(a, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    h, w = H // 4, W // 4; g, hd, nc = 12, 60, 5
    can = np.full((2 * (h + hd + g), nc * (w + g)), 255, np.uint8)
    for i, m in enumerate(PANELS):
        y, x = (i // nc) * (h + hd + g), (i % nc) * (w + g)
        t = TITLE[m] + (f"   AUC {res[m]:.3f}" if m in res else "")
        cv2.putText(can, t, (x + 8, y + 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3, cv2.LINE_AA)
        f = o / f"{m}.png"
        if m == "pred" or f.exists():
            can[y + hd:y + hd + h, x:x + w] = q(pred if m == "pred" else cv2.imread(str(f), 0))
    cv2.imwrite(str(o / "collage.png"), can)
    (o / "scores.json").write_text(json.dumps(res, indent=1))
    print(name, {k: round(v, 3) for k, v in res.items() if k in MAPS}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("segments", nargs="+", type=Path); ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("DC_WORKERS", "8")))
    a = ap.parse_args()
    for d in a.segments:
        run(d, a.out, a.workers)
    print("done", flush=True)
