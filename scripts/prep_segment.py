#!/usr/bin/env python3
"""Whole segment at 7.91 um for research/directional_change/notes/segments.py and viewer_data.py.

The surface volume is read from the open-data bucket at OME-Zarr pyramid level 2 (in-plane 4 r, depth r) and
resampled to 7.91 um: in-plane bilinear, depth by exact area resampling of the native layers to
round(D r / 7.91) layers, uint8.  The community prediction (native raster r) is area-resampled to 7.91 um.
Mask = mesh voxels (central native layer of level 2 > 0).
Writes <out>/<name>/{vol.npy, pred.png, mask.png, meta.json}

  python scripts/prep_segment.py <name> [...] | all        segments of data/segments.json (the nine of the article)
  python scripts/prep_segment.py <name> <sample> <segment> <surface volume .zarr, path in the bucket> <prediction .tif>
                                 [--raster 2.4] [--out data/segments] [--box y0 y1 x0 x1 at level 2]
A segment needs 2 - 6 GB of disk for vol.npy and about four times that while it is fetched."""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, s3fs, tifffile, zarr

ROOT = Path(__file__).resolve().parents[1]
BK = "vesuvius-challenge-open-data"
LEVEL = 2


def resample_matrix(D, n):
    edges_in = np.arange(D + 1, dtype=np.float64)
    edges_out = np.linspace(0, D, n + 1)
    A = np.zeros((n, D))
    for i in range(n):
        lo, hi = edges_out[i], edges_out[i + 1]
        A[i] = np.clip(np.minimum(edges_in[1:], hi) - np.maximum(edges_in[:-1], lo), 0, None)
    return A / A.sum(axis=1, keepdims=True)


def prepare(a, name, m0):
    r = float(m0["raster_um"]); seg = m0["segment"]
    od = a.out / name; od.mkdir(parents=True, exist_ok=True)
    if (od / "meta.json").exists():
        print(name, "already prepared", flush=True); return
    fs = s3fs.S3FileSystem(anon=True)
    z = f"{BK}/{m0['sv']}/{LEVEL}"
    za = json.loads(fs.cat(z + "/.zarray"))
    D, H2, W2 = za["shape"]; cz, cy, cx = za["chunks"]
    assert za["compressor"] is None and za["dtype"] == "|u1" and cz == D
    y0, y1, x0, x1 = a.box or (0, H2, 0, W2)
    raw_p = a.out / "_raw" / f"{name}_L{LEVEL}.npy"
    raw_p.parent.mkdir(parents=True, exist_ok=True)
    t = time.time(); nb = [0]
    if not (od / "raw_done").exists():
        raw = np.lib.format.open_memmap(raw_p, "w+", np.uint8, (D, y1 - y0, x1 - x0))
        keys = [(iy, ix) for iy in range(y0 // cy, (y1 - 1) // cy + 1) for ix in range(x0 // cx, (x1 - 1) // cx + 1)]

        def get(k):
            iy, ix = k
            for attempt in range(40):                     # survive network drop-outs
                try:
                    b = fs.cat(f"{z}/0/{iy}/{ix}")
                    break
                except FileNotFoundError:
                    return
                except Exception as e:                    # DNS / connection errors
                    if attempt == 39:
                        raise
                    print(f"  retry {iy},{ix} ({type(e).__name__}), attempt {attempt + 1}", flush=True)
                    time.sleep(min(60, 2 ** attempt))
            c = np.frombuffer(b, np.uint8).reshape(cz, cy, cx)
            nb[0] += len(b)
            gy0, gx0 = iy * cy, ix * cx
            sy0, sy1 = max(y0, gy0), min(y1, gy0 + cy); sx0, sx1 = max(x0, gx0), min(x1, gx0 + cx)
            raw[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = c[:, sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0]
        with ThreadPoolExecutor(16) as ex:
            for i, _ in enumerate(ex.map(get, keys)):
                if (i + 1) % 1000 == 0:
                    print(f"  {name}: {i + 1}/{len(keys)} chunks {nb[0] / 1e9:.2f} GB {time.time() - t:.0f}s", flush=True)
        raw.flush(); del raw
        (od / "raw_done").write_text(json.dumps({"bytes": nb[0], "s": time.time() - t}))
    dl = json.loads((od / "raw_done").read_text())
    raw = np.load(raw_p, mmap_mode="r")
    # resample to 7.91 um
    r2 = 4 * r
    f = r2 / 7.91
    h, w = y1 - y0, x1 - x0
    Ho, Wo = int(round(h * f)), int(round(w * f))
    n = int(round(D * r / 7.91))
    A = resample_matrix(D, n)
    vol = np.lib.format.open_memmap(od / "vol.npy", "w+", np.uint8, (n, Ho, Wo))
    cache = {}
    for i in range(n):
        acc = np.zeros((Ho, Wo), np.float64)
        for j in np.nonzero(A[i])[0]:
            if j not in cache:
                cache = {k: v for k, v in cache.items() if k >= j - 1}
                cache[j] = cv2.resize(np.asarray(raw[j], np.float32), (Wo, Ho), interpolation=cv2.INTER_LINEAR)
            acc += A[i, j] * cache[j]
        vol[i] = np.clip(np.round(acc), 0, 255).astype(np.uint8)
    vol.flush()
    del cache
    m = (cv2.resize(np.asarray(raw[D // 2]), (Wo, Ho), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cv2.imwrite(str(od / "mask.png"), m * 255)
    # prediction: native raster r, crop = level-2 box x 4
    tp = a.out / "_raw" / f"{name}_pred.tif"
    if not tp.exists():
        fs.get(f"{BK}/{m0['prediction']}", str(tp))
    with tifffile.TiffFile(tp) as tf:
        store = tf.pages[0].aszarr()
        Z = zarr.open(store, mode="r")
        Pn = np.asarray(Z[4 * y0:4 * y1, 4 * x0:4 * x1])
        pshape = tf.pages[0].shape
    if Pn.ndim == 3:
        Pn = Pn[..., 0]
    pinfo = {"pred_dtype": str(Pn.dtype), "pred_shape_native": list(pshape), "pred_minmax": [int(Pn.min()), int(Pn.max())]}
    assert Pn.dtype == np.uint8, Pn.dtype
    Pn = np.pad(Pn, ((0, 4 * h - Pn.shape[0]), (0, 4 * w - Pn.shape[1])))
    P = cv2.resize(Pn.astype(np.float32), (Wo, Ho), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(od / "pred.png"), np.clip(np.round(P), 0, 255).astype(np.uint8))
    meta = {"name": name, "sample": m0["sample"], "segment": seg,
            "native_raster_um": r, "native_layers": D, "zarr_level": LEVEL, "zarr_level_pitch_um": [r, r2, r2],
            "surface_volume": f"{BK}/{m0['sv']}", "reference": f"{BK}/{m0['prediction']}",
            "box_level2_y0y1x0x1": [y0, y1, x0, x1], "zarr_level2_shape": [D, H2, W2],
            "raster_um": 7.91, "resample": f"in-plane bilinear x{f:.4f} from {r2:.3f} um, depth exact area {D}->{n}",
            "bytes_downloaded_volume": dl["bytes"], "bytes_prediction_tif": tp.stat().st_size,
            "mask_frac": float(m.mean()), **pinfo}
    (od / "meta.json").write_text(json.dumps(meta, indent=1))
    raw_p.unlink()
    print(name, (n, Ho, Wo), f"{dl['bytes'] / 1e9:.2f} GB", pinfo, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("args", nargs="+", help="names of data/segments.json or 'all'; or: name sample segment surface-volume prediction")
    ap.add_argument("--raster", type=float, default=2.4); ap.add_argument("--out", type=Path, default=ROOT / "data" / "segments")
    ap.add_argument("--box", nargs=4, type=int)
    a = ap.parse_args()
    known = {s["name"]: s for s in json.loads((ROOT / "data" / "segments.json").read_text())}
    if a.args == ["all"] or all(n in known for n in a.args):
        for n in (known if a.args == ["all"] else a.args):
            s = known[n]; prepare(a, n, {"raster_um": a.raster, "segment": s["segment"], "sample": s["sample"], "sv": s["surface_volume"], "prediction": s["prediction"]})
    else:
        name, sample, segment, sv, prediction = a.args
        prepare(a, name, {"raster_um": a.raster, "segment": segment, "sample": sample, "sv": sv, "prediction": prediction})
