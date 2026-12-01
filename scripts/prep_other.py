#!/usr/bin/env python3
"""Segments of other scrolls (data/other.json: PHerc. 0009B, Appendix B of the write-up), prepared like the
Scroll 1 segments for research/directional_change/notes/segments.py: <out>/<name>/{vol.npy, mask.png, pred.png,
meta.json}.  The pyramid level and the pitches are read from the volume, so scans of other pitches work as well;
an entry without an ink prediction ("prediction": null) gets an all-zero pred.png.

  python scripts/prep_other.py <name> [...] | all  [--out data/other]
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import s3fs
import tifffile

from prep_segment import resample_matrix

ROOT = Path(__file__).resolve().parents[1]
BK = "vesuvius-challenge-open-data"


def prepare_segment(e, out):
    """A published segment at 7.91 um: the coarsest pyramid level with an in-plane pitch of at most 9.7 um, in-plane
    bilinear, depth by exact area resampling; the prediction, if the entry has one, area-resampled."""
    name, pred, sv = e["name"], e["prediction"], e["surface_volume"]
    od = out / name; od.mkdir(parents=True, exist_ok=True)
    fs = s3fs.S3FileSystem(anon=True)
    sc = [d["coordinateTransformations"][0]["scale"] for d in json.loads(fs.cat(f"{BK}/{sv}/.zattrs"))["multiscales"][0]["datasets"]]
    LEVEL = max(i for i, s in enumerate(sc) if s[1] <= 9.7)
    rz, r2 = sc[LEVEL][0], sc[LEVEL][1]
    assert sc[LEVEL][1] == sc[LEVEL][2]
    z = f"{BK}/{sv}/{LEVEL}"
    za = json.loads(fs.cat(z + "/.zarray"))
    D, h, w = za["shape"]; cz, cy, cx = za["chunks"]
    assert za["compressor"] is None and za["dtype"] == "|u1" and cz == D and za.get("dimension_separator") == "/", za
    raw_p = out / "_raw" / f"{name}_L{LEVEL}.npy"
    raw_p.parent.mkdir(parents=True, exist_ok=True)
    t = time.time(); nb = [0]
    raw = np.lib.format.open_memmap(raw_p, "w+", np.uint8, (D, h, w))
    keys = [(iy, ix) for iy in range((h - 1) // cy + 1) for ix in range((w - 1) // cx + 1)]

    def get(k):
        iy, ix = k
        for attempt in range(40):                     # survive network drop-outs
            try:
                b = fs.cat(f"{z}/0/{iy}/{ix}")
                break
            except FileNotFoundError:
                return
            except Exception as e:
                if attempt == 39:
                    raise
                print(f"  retry {iy},{ix} ({type(e).__name__}), attempt {attempt + 1}", flush=True)
                time.sleep(min(60, 2 ** attempt))
        c = np.frombuffer(b, np.uint8).reshape(cz, cy, cx)
        nb[0] += len(b)
        gy0, gx0 = iy * cy, ix * cx
        raw[:, gy0:gy0 + cy, gx0:gx0 + cx] = c[:, :min(cy, h - gy0), :min(cx, w - gx0)]
    with ThreadPoolExecutor(32) as ex:
        for i, _ in enumerate(ex.map(get, keys)):
            if (i + 1) % 1000 == 0:
                print(f"  {name}: {i + 1}/{len(keys)} chunks {nb[0] / 1e9:.2f} GB {time.time() - t:.0f}s", flush=True)
    raw.flush(); del raw
    raw = np.load(raw_p, mmap_mode="r")
    f = r2 / 7.91
    Ho, Wo = int(round(h * f)), int(round(w * f))
    n = int(round(D * rz / 7.91))
    A = resample_matrix(D, n)
    vol = np.lib.format.open_memmap(od / "vol.npy", "w+", np.uint8, (n, Ho, Wo))
    cache = {}
    for i in range(n):
        acc = np.zeros((Ho, Wo), np.float32)
        for j in np.nonzero(A[i])[0]:
            if j not in cache:
                cache = {k: v for k, v in cache.items() if k >= j - 1}
                cache[j] = cv2.resize(np.asarray(raw[j], np.float32), (Wo, Ho), interpolation=cv2.INTER_LINEAR)
            acc += np.float32(A[i, j]) * cache[j]
        vol[i] = np.clip(np.round(acc), 0, 255).astype(np.uint8)
    vol.flush()
    del cache
    m = (cv2.resize(np.asarray(raw[D // 2]), (Wo, Ho), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cv2.imwrite(str(od / "mask.png"), m * 255)
    pinfo = {}
    if pred:
        tp = out / "_raw" / f"{name}_pred.tif"
        fs.get(f"{BK}/{pred}", str(tp))
        Pn = tifffile.imread(tp)
        if Pn.ndim == 3:
            Pn = Pn[..., 0]
        assert Pn.dtype == np.uint8, Pn.dtype
        k = Pn.shape[0] / h                            # prediction raster = a finer level of the same volume
        pinfo = {"pred_shape_native": list(Pn.shape), "pred_minmax": [int(Pn.min()), int(Pn.max())], "pred_per_level_px": [k, Pn.shape[1] / w]}
        assert abs(k - round(k)) < 0.02 and abs(Pn.shape[1] / w - round(k)) < 0.02 and round(k) in (1, 2, 4, 8, 16), pinfo
        P = cv2.resize(Pn, (Wo, Ho), interpolation=cv2.INTER_AREA)
        tp.unlink()
    else:
        P = np.zeros((Ho, Wo), np.uint8)
    cv2.imwrite(str(od / "pred.png"), P)
    ys, xs = np.nonzero(m)
    bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    meta = {"name": name, "sample": e["sample"], "segment": e["segment"], "native_pitch_um": sc[0][1], "native_layers": D, "native_layer_pitch_um": rz,
            "zarr_level": LEVEL, "zarr_level_pitch_um": sc[LEVEL], "surface_volume": f"{BK}/{sv}", "prediction": pred and f"{BK}/{pred}",
            "raster_um": 7.91, "shape": [n, Ho, Wo], "size_mm": [round(Ho * 7.91e-3, 1), round(Wo * 7.91e-3, 1)],
            "papyrus_bbox_mm": [round(bh * 7.91e-3, 1), round(bw * 7.91e-3, 1)], "area_cm2": round(float(m.sum()) * 7.91e-4 ** 2, 1),
            "footprint_fill": round(float(m.sum() / (bh * bw)), 3), "mask_frac": float(m.mean()),
            "nonzero_frac_in_mask": float((np.asarray(vol[n // 2])[m > 0] > 0).mean()),
            "bytes_downloaded_volume": nb[0], "download_s": time.time() - t, **pinfo}
    (od / "meta.json").write_text(json.dumps(meta, indent=1))
    raw_p.unlink()
    print(name, (n, Ho, Wo), f"{nb[0] / 1e9:.2f} GB", pinfo, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="names of data/other.json, or 'all'"); ap.add_argument("--out", type=Path, default=ROOT / "data" / "other")
    a = ap.parse_args()
    for e in json.loads((ROOT / "data" / "other.json").read_text()):
        if a.names == ["all"] or e["name"] in a.names:
            if (a.out / e["name"] / "meta.json").exists():
                print(e["name"], "already prepared", flush=True)
            else:
                prepare_segment(e, a.out)
