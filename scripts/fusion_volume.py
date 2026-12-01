#!/usr/bin/env python3
"""Fusion volume of a prepared segment for the 3-D viewer: per voxel the mean of three texture descriptors, each
scaled to [0, 1] over the segment: Laws texture energy, a wavelet energy and the long-run emphasis.  It is the
fusion of our earlier texture study before its projection over depth.

The descriptors are not part of this repository.  The script needs the code published at
https://doi.org/10.5281/zenodo.24392114 (module scripts/full_all10/full_segment_all10.py and what it imports):

  FUSION_CODE=<its scripts folder> python scripts/fusion_volume.py data/segments/<name> [--workers 4]

Writes <segment>/fusion.npy (uint8, same shape as vol.npy).  viewer3d/serve.py then offers the volume "fusion" for
this segment.  About ten minutes for a segment of 7000 x 4000 px on four cores.
"""
import argparse
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

code = Path(os.environ["FUSION_CODE"]); sys.path[:0] = [str(code / "full_all10"), str(code), str(code / "transfer_x")]
import full_segment_all10 as F    # noqa: E402

KEYS = ("lte", "wav", "lre")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("segment", type=Path); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    vol = np.load(a.segment / "vol.npy", mmap_mode="r"); D, H, W = vol.shape
    mask = np.zeros((H, W), bool); m = cv2.imread(str(a.segment / "mask.png"), 0) > 0; mask[:m.shape[0], :m.shape[1]] = m[:H, :W]
    with tempfile.TemporaryDirectory(dir=a.segment) as tmp:
        tmp = Path(tmp); mp = tmp / "mask.npy"; np.save(mp, mask)
        rows = np.nonzero(mask.any(1))[0]                                    # grey-level cuts and tiles as F.run_setting
        samp = np.concatenate([np.asarray(vol[:, y][:, mask[y]]).T.ravel() for y in rows[::7]])
        edges = {lv: np.quantile(samp, np.linspace(0, 1, lv + 1)[1:-1]) for lv in sorted(set(F.levels_needed().values()))}
        p2 = {k: tmp / f"{k}_2d.npy" for k in KEYS}; p3 = {k: tmp / f"{k}_3d.npy" for k in KEYS}
        for k in KEYS:
            np.lib.format.open_memmap(p2[k], "w+", np.float32, (H, W)).flush(); np.lib.format.open_memmap(p3[k], "w+", np.float32, (D, H, W)).flush()
        tiles = [t for t in F.tiles(H, W, 768, False) if mask[t[0][0]:t[0][1], t[0][2]:t[0][3]].any()]
        jobs = [((a.segment / "vol.npy", 0, H, 0, W), 0, D - 1, mp, edges, b, r, p2, p3, KEYS, None, {}) for b, r in tiles]
        lo = {k: np.inf for k in KEYS}; hi = {k: -np.inf for k in KEYS}; smp = {k: [] for k in KEYS}
        with ProcessPoolExecutor(a.workers) as ex:
            for i, r in enumerate(ex.map(F.tile_job, jobs)):
                for k in KEYS:
                    lo[k] = min(lo[k], r[k][0]); hi[k] = max(hi[k], r[k][1]); smp[k].append(r[k][2])
                print(f"tile {i + 1}/{len(jobs)}", flush=True)
        bd = {k: F.bounds(k, lo[k], hi[k], np.concatenate(smp[k])) for k in KEYS}
        out = np.lib.format.open_memmap(a.segment / "fusion.npy", "w+", np.uint8, (D, H, W))
        for y in range(0, H, 256):
            s = slice(y, min(H, y + 256))
            f = sum(np.clip((np.load(p3[k], mmap_mode="r")[:, s] - bd[k]["lo"]) / max(bd[k]["hi"] - bd[k]["lo"], 1e-12), 0, 1) for k in KEYS) / 3
            out[:, s] = np.where(mask[s][None], f * 255, 0).astype(np.uint8)
        out.flush()
    print("written", a.segment / "fusion.npy", {k: (round(bd[k]["lo"], 3), round(bd[k]["hi"], 3)) for k in KEYS})
