#!/usr/bin/env python3
"""Data for the 3-D voxel viewer (viewer3d/) of whole segments at 7.91 um.

A segment is cut into regions of 512 x 512 px; for a region every voxel of the volumes of the table VOLUMES
(all layers, no sampling) is stored as uint8.  The volumes are the per-voxel amplitudes behind the maps of the
article; besides them a region holds the depth of the written face ('down', layer index * 4) and the community
prediction per pixel ('pred').
Scaling to 0-255 is the same for all regions of a segment: raw as is; the others from 0 to the 99.9th percentile
over 16 regions spread evenly over the segment.  index.json also holds, per volume and layer, the percentile of
the features (features.Q, key q95) in the same units: voxels above it are the events counted by SPEX, GREX and LEX.

  python viewer_data.py <segment dir> --out <viewer3d dir> [--index-only] [--workers 6]
  viewer3d/serve.py computes missing regions on request, so --index-only is enough to browse a segment.
Output: <out>/<name>/index.json, r3_<row>_<col>/<volume>.u8.gz (gzip of uint8 in C order: layer, y, x)

Used as a module by viewer3d/serve.py: Segment, build_index, write_region, write_regions, missing_regions.
A new volume is one entry of VOLUMES (and a new index.json of the segments that should show it).  A segment with
fusion.npy (scripts/fusion_volume.py) also shows the volume "fusion".
"""
import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, Optional

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cv2
import numpy as np
import scipy.ndimage as nd

import features as SX

R, PAD, PX = 512, 64, 7.91        # region side and its computing margin (px), voxel size (um)
PREFIX = "r3_"                    # region folders; change it when the settings of features.py change
LIMIT_REGIONS = 16                # regions that set the common scaling and the per-layer percentiles
OVERVIEWS = ("pred", "meanz", "maxz", "spex", "spex+", "spex-", "grex", "igrex", "lex", "grms")   # PNGs of segments.py
OVERVIEW_SCALE = 16               # overview_<map>.png = whole-segment map reduced by this factor

# Scaling rules of a volume: (percentile of the lower limit or None for 0, percentile of the upper limit).
AS_IS = None                      # already 0-255
FROM_ZERO = (None, 99.9)


class Block:
    """One region of the CT volume, read with a margin, and what the volumes compute from."""

    def __init__(self, vol_path, ty, tx, H, W):
        y0, x0 = ty * R, tx * R
        ys, xs = max(0, y0 - PAD), max(0, x0 - PAD); ye, xe = min(H, y0 + R + PAD), min(W, x0 + R + PAD)
        ye -= (ye - ys) % 2; xe -= (xe - xs) % 2                     # even sides: the Laws masks work at half size
        self.v = np.asarray(np.load(vol_path, mmap_mode="r")[:, ys:ye, xs:xe]).astype(np.float32)
        self.folder, self.box = Path(vol_path).parent, (slice(None), slice(ys, ye), slice(xs, xe))
        self.p = SX.params(PX, PX)
        self.core = (slice(None), slice(y0 - ys, min(y0 + R, ye) - ys), slice(x0 - xs, min(x0 + R, xe) - xs))   # the region without the margin

    @cached_property
    def operators(self):
        return SX.operators(self.p)

    def per_layer(self, f):
        return np.stack([f(x) for x in self.v])


def _operator(name):
    return lambda b: b.per_layer(b.operators[name])


def _laws_excess(b):
    """Laws masks at 2x: box share of |R| above the layer's percentile, summed over the 26 masks."""
    D, h, w = b.v.shape
    vs = np.stack([cv2.resize(x, (w // 2, h // 2), interpolation=cv2.INTER_AREA) for x in b.v]); nz = vs > 0; e = 0
    for name, r in SX.laws_responses(vs):
        if name != "LLL":
            a = np.abs(r)
            th = np.array([np.percentile(x[m], SX.Q) if m.sum() > 100 else np.inf for x, m in zip(a, nz)], np.float32)
            e = e + nd.uniform_filter((a > th[:, None, None]).astype(np.float32), size=(3, 9, 9), mode="reflect")
    return np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR) for x in e])


@dataclass(frozen=True)
class Volume:
    key: str                      # file name <key>.u8.gz and key in index.json
    title: str
    compute: Callable             # Block -> float volume of the block (layer, y, x)
    scale: Optional[tuple]        # AS_IS or FROM_ZERO


VOLUMES = (
    Volume("raw", "CT intensity", lambda b: b.v, AS_IS),
    Volume("spex", "SPEX: closing - opening", _operator("spex"), FROM_ZERO),                       # disk 16 um; = white + black top-hat
    Volume("spex_plus", "SPEX+: white top-hat (bright specks)", _operator("spex+"), FROM_ZERO),
    Volume("spex_minus", "SPEX-: black top-hat (dark pockets)", _operator("spex-"), FROM_ZERO),
    Volume("grex", "GREX: gradient magnitude", _operator("grex"), FROM_ZERO),                     # sigma 4 um
    Volume("igrex", "IGREX: minor eigenvalue (isotropic gradient)", _operator("igrex"), FROM_ZERO),   # structure tensor, window 32 um
    Volume("grms", "gradient strength G (GRMS)", lambda b: b.per_layer(lambda x: SX.G_layer(x, b.p)), FROM_ZERO),   # window 160 um
    Volume("lex", "LEX: Laws, share of strong responses", _laws_excess, FROM_ZERO),
)


FUSION = Volume("fusion", "Fusion: Laws energy, wavelet, long-run emphasis", lambda b: np.asarray(np.load(b.folder / "fusion.npy", mmap_mode="r")[b.box], np.float32), FROM_ZERO)


def volumes(folder):
    """The volumes of a segment: VOLUMES, and the fusion volume where scripts/fusion_volume.py has written one."""
    return VOLUMES + ((FUSION,) if (Path(folder) / "fusion.npy").exists() else ())


def region_volumes(vol_path, ty, tx, H, W):
    """Float volumes {key: (layer, y, x)} of one region and the depth of its falling face (y, x)."""
    b = Block(vol_path, ty, tx, H, W)
    return {v.key: v.compute(b)[b.core] for v in volumes(b.folder)}, SX.down_surface(b.v, b.p)[b.core[1:]]


def region_statistics(job):
    """Scaling limits {key: [low, high]} and per-layer percentiles {key: [layer]} of one region (job of build_index)."""
    V, _ = region_volumes(*job); vols = volumes(Path(job[0]).parent)
    m = V["raw"] > 0

    def limits(v):
        if v.scale is AS_IS:
            return [0.0, 255.0]
        low, high = v.scale
        return [0.0 if low is None else float(np.percentile(V[v.key][m], low)), float(np.percentile(V[v.key][m], high))]
    q = lambda a: [float(np.percentile(x[n], SX.Q)) if n.sum() > 1000 else float("nan") for x, n in zip(a, m)]
    return {v.key: limits(v) for v in vols}, {v.key: q(V[v.key]) for v in vols}


class Segment:
    """A prepared segment folder (scripts/prep_segment.py): vol.npy, mask.png, pred.png."""

    def __init__(self, folder):
        self.folder, self.name, self.vol_path = folder, folder.name, folder / "vol.npy"
        self.D, self.H, self.W = D, H, W = np.load(self.vol_path, mmap_mode="r").shape
        fit = lambda x: np.pad(x[:H, :W], ((0, H - min(H, x.shape[0])), (0, W - min(W, x.shape[1]))))
        self.mask = fit(cv2.imread(str(folder / "mask.png"), 0)) > 0
        self.pred = fit(cv2.imread(str(folder / "pred.png"), 0))

    @staticmethod
    def cell(a, ty, tx):
        return a[ty * R:(ty + 1) * R, tx * R:(tx + 1) * R]

    def regions(self, cover=0.01):
        """(row, col) of the regions with more than the share `cover` inside the mask."""
        return [(ty, tx) for ty in range(-(-self.H // R)) for tx in range(-(-self.W // R)) if self.cell(self.mask, ty, tx).mean() > cover]

    def job(self, ty, tx, limits, out):
        """Argument of write_region (small and picklable, for a process pool)."""
        return self.vol_path, ty, tx, self.H, self.W, limits, out, self.cell(self.pred, ty, tx)


def region_dir(out, ty, tx):
    return out / f"{PREFIX}{ty}_{tx}"


def write_region(job):
    """Compute one region and write all its files into <out>/r3_<row>_<col>/."""
    vol_path, ty, tx, H, W, limits, out, pred = job
    V, down = region_volumes(vol_path, ty, tx, H, W)
    d = region_dir(out, ty, tx); d.mkdir(exist_ok=True)

    def put(name, arr):
        full = np.zeros(arr.shape[:-2] + (R, R), np.uint8); full[..., :arr.shape[-2], :arr.shape[-1]] = arr   # edge regions are zero-padded to R
        tmp = d / f"{name}.u8.gz.tmp"; tmp.write_bytes(gzip.compress(full.tobytes(), 4))
        tmp.replace(d / f"{name}.u8.gz")                             # a reader never sees a half-written file
    for v in volumes(Path(vol_path).parent):
        if v.key not in limits:
            raise KeyError(f"index.json has no limits for volume '{v.key}': delete it to have it rebuilt")
        lo, hi = limits[v.key]
        put(v.key, (np.clip((V[v.key] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
    put("down", np.clip(np.rint(down * 4), 0, 255).astype(np.uint8))
    put("pred", pred)                                                # written last: its presence marks a complete region
    return ty, tx


def missing_regions(index, out):
    """Regions of index.json that are not complete on disk."""
    return [(ty, tx) for ty, tx in index["regions"] if not (region_dir(out, ty, tx) / "pred.u8.gz").exists()]


def write_regions(segment, regions, limits, out, workers):
    """Write the given regions in a process pool; yields (row, col) as each one is done."""
    ex = ProcessPoolExecutor(workers)
    try:
        yield from ex.map(write_region, [segment.job(ty, tx, limits, out) for ty, tx in regions])
    finally:
        ex.shutdown(cancel_futures=True)


def build_index(folder, out, workers):
    """index.json of one segment: regions, the common scaling and the per-layer 95th percentiles (from 16 regions)."""
    s = Segment(folder); out.mkdir(parents=True, exist_ok=True)
    regs = s.regions()
    full = s.regions(cover=0.95) or regs
    pick = full[::max(1, len(full) // LIMIT_REGIONS)][:LIMIT_REGIONS]            # evenly spaced, no random choice
    with ProcessPoolExecutor(workers) as ex:
        stats = list(ex.map(region_statistics, [(s.vol_path, ty, tx, s.H, s.W) for ty, tx in pick]))
    vols = volumes(folder); keys = [v.key for v in vols]
    lim = {k: [float(np.median([st[0][k][i] for st in stats])) for i in (0, 1)] for k in keys}
    q95 = {k: [float(np.clip((np.nanmedian([st[1][k][z] for st in stats]) - lim[k][0]) / (lim[k][1] - lim[k][0]), 0, 1) * 255) for z in range(s.D)] for k in keys}
    idx = {"name": s.name, "dims": {"D": s.D, "H": s.H, "W": s.W}, "R": R, "px_um": PX, "regions": regs, "limits": lim, "q95": q95, "prefix": PREFIX, "percentile": SX.Q,
           "band": {"shift": SX.SHIFT_UM / PX, "half": 1.25 * SX.SIGMA_Z_UM / PX},
           "volumes": [{"key": v.key, "title": v.title} for v in vols], "overviews": list(OVERVIEWS), "overview_scale": OVERVIEW_SCALE}
    (out / "index.json").write_text(json.dumps(idx))
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segment", type=Path); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--index-only", action="store_true"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = a.out / a.segment.name
    idx = build_index(a.segment, out, a.workers); print(a.segment.name, idx["dims"], len(idx["regions"]), "regions", flush=True)
    if not a.index_only:
        for i, _ in enumerate(write_regions(Segment(a.segment), idx["regions"], idx["limits"], out, a.workers)):
            if (i + 1) % 25 == 0:
                print(f"  region {i + 1}/{len(idx['regions'])}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
