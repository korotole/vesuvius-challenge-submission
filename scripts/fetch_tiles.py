#!/usr/bin/env python3
"""Fetch the human-labelled tiles of data/tiles.json from the Vesuvius Challenge open data
(s3://vesuvius-challenge-open-data, anonymous): 80 tiles of PHerc. Paris 4, and three tiles of PHerc. 0009B (entries
with "sample") for research/directional_change/notes/other_scroll.py.  A tile is 1688 x 1688 px of the 2.4 um scan
raster (4.05 mm).

  python scripts/fetch_tiles.py           7.91 um: level 1 of the surface volume (4.8 um, 109 layers), each layer
                                          area-resampled to 512 x 512 px and the depth to 33 layers
                                          -> data/human_labels/<sample>_<segment>/<tile>/{vol79.npy,
                                             inklabels79_pad.png, supervision79_pad.png}; the label rasters carry
                                             a margin of 24 px
  python scripts/fetch_tiles.py --hires   also the 80 PHerc. Paris 4 tiles at 4.8 um (level 1) and at 2.4 um (level 0),
                                          109 layers, for the resolution table (31 GB)
                                          -> data/hires/<L1|L0>/PHercParis4_<segment>/<tile>/{vol.npy, ink.png, sup.png}
About 85 MB are read per tile at 7.91 um.  Finished tiles are skipped.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import zarr

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "s3://vesuvius-challenge-open-data"
S1 = "PHercParis4/segments/{}/"                # volume and labels of a PHerc. Paris 4 tile, completed below
SIDE, MARGIN = 1688, 24        # tile side at 2.4 um; label margin in px at 7.91 um


def open_array(path):
    return zarr.open_array(f"{BUCKET}/{path}", mode="r", storage_options={"anon": True})


def volume(t, level):
    f = 2 ** level
    a = open_array(f"{t.get('volume', S1.format(t['segment']) + 'surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr')}/{level}")
    return np.asarray(a[:, t["y0"] // f:t["y0"] // f + SIDE // f, t["x0"] // f:t["x0"] // f + SIDE // f])


def label(t, name, margin, size):
    a = open_array(f"{t.get('labels', S1.format(t['segment']) + 'ink-labels/2.4um-volume-20260411134726/20260918')}/{name}.zarr/0")
    lab = np.asarray(a[t["y0"] - margin:t["y0"] + SIDE + margin, t["x0"] - margin:t["x0"] + SIDE + margin]).astype(np.float32)
    return np.clip(cv2.resize(lab, (size, size), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)


def depth_matrix(D, n):
    """Exact area resampling of D layers to n layers."""
    e_in, e_out = np.arange(D + 1, dtype=np.float64), np.linspace(0, D, n + 1)
    A = np.array([np.clip(np.minimum(e_in[1:], hi) - np.maximum(e_in[:-1], lo), 0, None) for lo, hi in zip(e_out[:-1], e_out[1:])])
    return A / A.sum(1, keepdims=True)


def fetch79(t):
    d = ROOT / "data" / "human_labels" / f"{t.get('sample', 'PHercParis4')}_{t['segment']}" / t["tile"]
    if (d / "done").exists():
        return f"{d.parent.name}/{d.name}: cached"
    d.mkdir(parents=True, exist_ok=True); vol = volume(t, 1)
    xy = np.stack([cv2.resize(v, (512, 512), interpolation=cv2.INTER_AREA) for v in vol.astype(np.float32)])
    A = depth_matrix(len(xy), int(round(len(xy) * 2.4 / 7.91)))
    np.save(d / "vol79.npy", np.clip(np.round(np.tensordot(A, xy.astype(np.float64), axes=(1, 0))), 0, 255).astype(np.uint8))
    for name in ("inklabels", "supervision"):
        cv2.imwrite(str(d / f"{name}79_pad.png"), label(t, name, int(round(MARGIN * SIDE / 512)), 512 + 2 * MARGIN))
    (d / "done").write_text("")
    return f"{d.parent.name}/{d.name}: fetched"


def fetch_hires(t, level):
    d = ROOT / "data" / "hires" / f"L{level}" / f"PHercParis4_{t['segment']}" / t["tile"]
    if (d / "done").exists():
        return f"L{level} {d.parent.name}/{d.name}: cached"
    d.mkdir(parents=True, exist_ok=True); np.save(d / "vol.npy", volume(t, level))
    for name, out in (("inklabels", "ink"), ("supervision", "sup")):
        cv2.imwrite(str(d / f"{out}.png"), label(t, name, 0, SIDE // 2 ** level))
    (d / "done").write_text("")
    return f"L{level} {d.parent.name}/{d.name}: fetched"


if __name__ == "__main__":
    tiles = json.loads((ROOT / "data" / "tiles.json").read_text())
    jobs = [(fetch79, t) for t in tiles]; tiles = [t for t in tiles if "sample" not in t]
    if "--hires" in sys.argv:
        jobs += [(fetch_hires, t, level) for level in (1, 0) for t in tiles]
    with ThreadPoolExecutor(4) as ex:
        for msg in ex.map(lambda j: j[0](*j[1:]), jobs):
            print(msg, flush=True)
