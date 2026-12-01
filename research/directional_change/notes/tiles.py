#!/usr/bin/env python3
"""SPEX, SPEX+ / SPEX-, GREX, IGREX, LEX and GRMS on the human-labelled Scroll 1 tiles: scores, maps and sweeps
(per-tile AUC against the human label; a 32 um band on both sides of every label edge is not scored).

  python tiles.py base     the 80 tiles at 7.91 um, and the tiles at 4.8 um (L1) and 2.4 um (L0):
                               per-tile AUC, interior AUC, MCC at the Otsu threshold and at the best threshold;
                               maps of the 7.91 um tiles in out/directional_change/notes/tile_maps (512 px, uint8)
  python tiles.py sweep    Scroll 1 tiles, 7.91 um, the six features read at the face with one setting changed:
                               centre and width of the depth weight, pooling box, hard 32 um band at the face, no
                               surface (all layers)
  python tiles.py pct      percentile x size (disk radius of SPEX, SPEX+, SPEX-; derivative scale of GREX, IGREX;
                               percentile of LEX) on the Scroll 1 tiles at 7.91 um, and for SPEX and GREX also at
                               4.8 and 2.4 um; the setting chosen on seven segments and scored on the eighth
Output: results/tiles.json, sweep.json, percentile.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cv2
import numpy as np
import scipy.ndimage as nd

import features as SX                  # noqa: E402  (after the thread settings)

REPO = SX.REPO
cv2.setNumThreads(1)
MAPS = SX.OPS + ("lex", "grms")
W = int(os.environ.get("DC_WORKERS", "4"))
SHIFTS = (-72, -56, -40, -24, -8, 0, 8, 24, 40, 56, 72)      # centre of the depth weight from the face, um (8 = article)
SIGZ = (8, 12, 20, 28, 40, 64)                              # width of the depth weight, um (20 = article)
BOXES = (9, 17, 41, 81)                                     # pooling box, px (41 = article)


def masks(ink, sup, px):
    """Scored area, the area of the interior score (ink eroded by 63 um, papyrus at least 127 um from ink), and
    whether the interior has enough pixels."""
    ok = SX.scored(ink, sup, px); e = lambda um: max(1, round(um / px))
    core = nd.binary_erosion(ink, iterations=e(63)); far = ~nd.binary_dilation(ink, iterations=e(127))
    return ok, sup & (core | far), core[sup].sum() > 50 and far[sup].sum() > 50


def base_job(a):
    grid, case, tile = a
    v, ink, sup, px, dz = SX.load(grid, case, tile); v = v.astype(np.float32)
    ok, mm, has_int = masks(ink, sup, px)
    M = SX.features(v, px, dz) if grid == "79" else SX.maps(v, px, dz)                # LEX and GRMS at 7.91 um only
    r = {"grid": grid, "case": case, "tile": tile, "ink_px": int(ink[ok].sum())}
    u8 = {}
    for m in MAPS:
        if m not in M:
            continue
        x = M[m]
        lo, hi = np.percentile(x[sup], [1, 99]) if sup.any() else (0, 1)
        u = np.where(sup, np.clip((x - lo) / (hi - lo + 1e-9), 0, 1) * 255, 0).astype(np.uint8); u8[m] = u
        y = ink[ok]; ot = cv2.threshold(u[sup].reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)[0]
        r[m] = {"auc": SX.auc(x[ok], y), "interior": SX.auc(x[mm], ink[mm]) if has_int else None,
                "mcc_otsu": SX.mcc(u[ok] > ot, y), "mcc_best": max(SX.mcc(u[ok] >= th, y) for th in range(1, 255, 4))}
    if grid == "79":
        d = SX.OUT / "tile_maps"; d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{case}__{tile}.npz", lab=ink, sup=sup, **u8)
    return r


def base():
    jobs = [(g, c, t) for g in ("79", "L1", "L0") for c, t in SX.tiles(g)]
    with ProcessPoolExecutor(W) as ex:
        res = list(ex.map(base_job, jobs))
    (REPO / "results" / "tiles.json").write_text(json.dumps(res, indent=1))
    for g in ("79", "L1", "L0"):
        rr = [r for r in res if r["grid"] == g]
        if rr:                                                      # 4.8 and 2.4 um only after fetch_tiles.py --hires
            print(f"{g:3} {len(rr):3} tiles  " + "  ".join(f"{SX.NAME[m]} {np.mean([r[m]['auc'] for r in rr]):.3f}/{np.mean([r[m]['mcc_otsu'] for r in rr]):.2f}"
                                                         for m in MAPS if m in rr[0]), flush=True)


KINDS = SX.OPS + ("lex",)


def sweep_job(a):
    case, tile = a
    v, ink, sup, px, dz = SX.load("79", case, tile); v = v.astype(np.float32); D = v.shape[0]
    ok = masks(ink, sup, px)[0]; p = SX.params(px, dz); k05, lo, hi = SX.face(v, p); ops = SX.operators(p)
    lay = np.arange(D)[:, None, None]
    full = lambda m: m if m.shape == ink.shape else cv2.resize(m, ink.shape[::-1], interpolation=cv2.INTER_LINEAR)
    pool = lambda m, box=p["box"]: cv2.GaussianBlur(cv2.blur(full(m).astype(np.float32), (box, box)), (0, 0), p["gs"])
    sc = lambda m: SX.auc(m[ok], ink[ok])
    out = {"case": case, "tile": tile}
    for kind in KINDS:
        if kind == "lex":
            E, kf = SX.laws_events(v, k05); E = E[0]
        else:
            E, kf = np.stack([SX.exceed(ops[kind](x), x) for x in v]).astype(np.float32), k05
        hard = ((lay >= kf - lo) & (lay <= kf + hi)).astype(np.float32)
        rd = lambda w: (E * w).sum(0) / np.maximum(np.broadcast_to(w, E.shape).sum(0), 1e-6)
        base = rd(SX.depth_weights(kf, D, dz))
        out[kind] = {"shift": {str(d): sc(pool(rd(SX.depth_weights(kf, D, dz, shift_um=d)))) for d in SHIFTS},
                     "sigma": {str(s): sc(pool(rd(SX.depth_weights(kf, D, dz, sigma_um=s)))) for s in SIGZ},
                     "box": {str(bx): sc(pool(base, bx)) for bx in BOXES},
                     "hard_band": sc(pool(rd(hard))), "all_depths": sc(pool(E.mean(0)))}
    return out


def sweep():
    with ProcessPoolExecutor(W) as ex:
        res = list(ex.map(sweep_job, SX.tiles()))
    summ = {}
    for kind in KINDS:
        s = {k: float(np.mean([r[kind][k] for r in res])) for k in ("hard_band", "all_depths")}
        for grp in ("shift", "sigma", "box"):
            s[grp] = {k: float(np.mean([r[kind][grp][k] for r in res])) for k in res[0][kind][grp]}
        summ[kind] = s
        print(f"\n{kind}: hard 32 um band {s['hard_band']:.3f}, all depths {s['all_depths']:.3f}")
        for grp in ("shift", "sigma", "box"):
            print(f"  {grp:6}" + "  ".join(f"{k}: {x:.3f}" for k, x in s[grp].items()))
    (REPO / "results" / "sweep.json").write_text(json.dumps({"summary": summ, "tiles": res}, indent=1))


# ---------------------------------------------------------------- percentile and size, finer and at three samplings
PCT2 = (80, 85, 90, 92, 94, 95, 96, 97, 98, 99)
SIZE_M = (8.0, 16.0, 32.0, 63.0)            # disk radius of SPEX, SPEX+ and SPEX-, um
SIZE_G = (4.0, 8.0)                         # derivative scale of GREX and IGREX, um
SIZE_L = (47.0,)                            # span of the Laws masks on the averaged volume, um (7.91 um raster only)
SIZES = {"spex": SIZE_M, "spex+": SIZE_M, "spex-": SIZE_M, "grex": SIZE_G, "igrex": SIZE_G, "lex": SIZE_L}
FINE = ("spex", "grex")                   # features also swept at 4.8 and 2.4 um
DEFAULT = {"spex": 16.0, "spex+": 16.0, "spex-": 16.0, "grex": 4.0, "igrex": 4.0, "lex": 47.0}


def pct_job(a):
    grid, case, tile = a
    v, ink, sup, px, dz = SX.load(grid, case, tile); v = v.astype(np.float32)
    ok = masks(ink, sup, px)[0]; p = SX.params(px, dz); k05 = SX.face(v, p)[0]
    wz = SX.depth_weights(k05, v.shape[0], dz); den = np.maximum(wz.sum(0), 1e-6)
    out = {"grid": grid, "case": case, "tile": tile}
    if grid == "79":
        E, kf = SX.laws_events(v, k05, PCT2); wl = SX.depth_weights(kf, v.shape[0], dz); dl = np.maximum(wl.sum(0), 1e-6)
        for i, q in enumerate(PCT2):
            m = SX.pool(cv2.resize((E[i] * wl).sum(0) / dl, ink.shape[::-1], interpolation=cv2.INTER_LINEAR), p)
            out[f"lex|{SIZE_L[0]:g}|{q}"] = SX.auc(m[ok], ink[ok])
    for kind, sizes in ((k, z) for k, z in SIZES.items() if k != "lex" and (grid == "79" or k in FINE)):
        for um in sizes:
            f = SX.operators(p, r=max(1, round(um / px)))[kind] if sizes is SIZE_M else SX.operators(p, sig=um / px)[kind]
            acc = np.zeros((len(PCT2),) + v.shape[1:], np.float32)
            for L in range(v.shape[0]):
                if wz[L].max() > 1e-3:
                    y = f(v[L]); nz = v[L] > 0
                    if nz.sum() > 1000:
                        for i, th in enumerate(np.percentile(y[nz], PCT2)):
                            acc[i] += (y > th) * wz[L]
            for i, q in enumerate(PCT2):
                m = SX.pool(acc[i] / den, p); out[f"{kind}|{um:g}|{q}"] = SX.auc(m[ok], ink[ok])
    return out


def pct():
    """Finer percentiles, at 7.91, 4.8 and 2.4 um; the setting chosen on seven segments and scored on the eighth."""
    jobs = [(g, c, t) for g in ("79", "L1", "L0") for c, t in SX.tiles(g)]
    with ProcessPoolExecutor(W) as ex:
        res = list(ex.map(pct_job, jobs))
    summ = {}
    for g in ("79", "L1", "L0"):
        rr = [r for r in res if r["grid"] == g]; segs = sorted({r["case"] for r in rr})
        if not rr:                                                  # 4.8 and 2.4 um only after fetch_tiles.py --hires
            continue
        for kind, sizes in SIZES.items():
            if g != "79" and kind not in FINE:
                continue
            keys = [f"{kind}|{um:g}|{q}" for um in sizes for q in PCT2]
            mean = lambda k, ss: float(np.mean([r[k] for r in rr if r["case"] in ss]))
            tab = {k: mean(k, segs) for k in keys}
            loso = [(max(keys, key=lambda k: mean(k, [x for x in segs if x != s])), s) for s in segs]     # chosen without segment s
            d = {"table": tab, "best": max(tab, key=tab.get), "loso_auc": float(np.mean([mean(k, [s]) for k, s in loso])),
                 "loso_choices": [k for k, _ in loso], "default_auc": tab[f"{kind}|{DEFAULT[kind]:g}|{SX.Q}"]}
            summ[f"{g} {kind}"] = d
            print(f"\n{g} {kind} ({len(rr)} tiles)   " + " ".join(f"{q:>6}" for q in PCT2))
            for um in sizes:
                print(f"   {um:5g} um            " + " ".join(f"{tab[f'{kind}|{um:g}|{q}']:.3f} " for q in PCT2))
            print(f"   default {d['default_auc']:.3f}   best {d['best']} {tab[d['best']]:.3f}   chosen on 7 segments, scored on the 8th: {d['loso_auc']:.3f}   choices {sorted(set(d['loso_choices']))}")
    (REPO / "results" / "percentile.json").write_text(json.dumps({"summary": summ, "tiles": res}, indent=1))


if __name__ == "__main__":
    {"base": base, "sweep": sweep, "pct": pct}[sys.argv[1]]()
