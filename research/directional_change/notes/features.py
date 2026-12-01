#!/usr/bin/env python3
"""Label-free texture features for flattened CT surface volumes: the face-band exceedance read and the features
built on it (SPEX, SPEX+ / SPEX-, GREX, IGREX, LEX), and GRMS.  Keys in code and result files:
spex = SPEX (speck-pocket exceedance), spex+ / spex- = SPEX+ / SPEX-, grex = GREX (gradient exceedance),
igrex = IGREX (isotropic gradient exceedance), lex = LEX (Laws exceedance), grms = GRMS.

    X[A](x, y) = Pool( sum_z w_z(x, y) 1[ A(I_z) > q-th percentile of A(I_z) over the layer ] / sum_z w_z(x, y) )

A is a local amplitude operator applied to every layer I_z; w is a normal depth weight (sigma 20 um) centred 8 um
past the written face of the papyrus (per column the strongest intensity fall along depth, smoothed over
0.45 mm); Pool is a box of 324 um followed by a Gaussian of 95 um; q = 97.  Operators:

    spex    morphological contrast  closing_r(I) - opening_r(I), disk radius r = 16 um  (= white + black top-hat)
    spex+   white top-hat  I - opening_r(I)     (bright specks)
    spex-   black top-hat  closing_r(I) - I     (dark pockets)
    grex    gradient magnitude  |grad I_sigma|, sigma = 4 um
    igrex   square root of the minor eigenvalue of the structure tensor g_w * (grad I grad I^T), w = 32 um
    lex    the 26 three-dimensional Laws masks (3 taps) on the volume averaged by 2 in-plane; events per mask
             and layer, local share in a box of 9 x 9 x 3 voxels, summed over the masks
    grms    sqrt(g_w * |grad I_sigma|^2), w = 160 um, mean of the three strongest layers of a column (no face,
             no events, no pooling)

All sizes are in um and converted with the pitch of the raster.  The module also holds what the scripts of this
folder share: paths, the labelled tiles (load, tiles) and the score (auc, mcc, scored).
"""
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as nd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "out" / "directional_change" / "notes"          # computed maps (not in the repository)
TILES = REPO / "data" / "human_labels"                         # scripts/fetch_tiles.py
HIRES = REPO / "data" / "hires"                                # scripts/fetch_tiles.py --hires
S1 = "PHercParis4"

OPS = ("spex", "spex+", "spex-", "grex", "igrex")
NAME = {"spex": "SPEX", "spex+": "SPEX+", "spex-": "SPEX-", "grex": "GREX", "igrex": "IGREX", "lex": "LEX", "grms": "GRMS"}
R_UM, Q, SIGMA_Z_UM, SHIFT_UM, WJ_UM = 16.0, 97, 20.0, 8.0, 32.0     # disk radius, percentile, depth weight, structure-tensor window
SIGMA_UM, WINDOW_UM, TOP_UM = 4.0, 160.0, 23.7                       # derivative scale; window and depth extent of GRMS
BOX_UM, GS_UM = 324.0, 95.0                                          # pooling: box, then Gaussian
SURF_UM, CELL_UM, HARD_UM = 7.91, 63.0, 31.6                         # face: smoothing, cell; hard band of the controls
EDGE_UM = 32.0                                                       # band at the label edge that is not scored
LAWS_AVG = 2    # shortcut: in-plane averaging of LEX fixed for the 7.91 um raster (masks span 47 um); scale by 7.91 / px for other rasters
LAWS3 = {"L": np.array([1.0, 2.0, 1.0]), "E": np.array([-1.0, 0.0, 1.0]), "S": np.array([-1.0, 2.0, -1.0])}
B = cv2.BORDER_REFLECT


def params(px, dz):
    """Sizes in pixels / layers for in-plane pitch px and layer pitch dz (um)."""
    return dict(px=px, dz=dz, box=max(3, int(round(BOX_UM / px)) | 1), gs=GS_UM / px, nb=max(2, int(round(HARD_UM / dz))),
                ntop=max(1, int(round(TOP_UM / dz))), surf=(SURF_UM / dz, SURF_UM / px, SURF_UM / px),
                cell05=max(1, int(round(CELL_UM / px))), sig=SIGMA_UM / px, win=WINDOW_UM / px)


def _gk(sigma, order):
    """scipy.ndimage Gaussian (derivative) weights, truncate 4, oriented for correlation as scipy applies them."""
    r = int(4.0 * sigma + 0.5); x = np.arange(-r, r + 1, dtype=np.float64)
    phi = np.exp(-0.5 * x * x / sigma ** 2); phi /= phi.sum()
    k = phi if order == 0 else -x / sigma ** 2 * phi
    return k[::-1].astype(np.float32).reshape(-1, 1)


def pool(a, p):
    return cv2.GaussianBlur(cv2.blur(a.astype(np.float32), (p["box"], p["box"])), (0, 0), p["gs"])


# ---------------------------------------------------------------- the written face and the depth weight
def down_surface(v, p):
    """Depth (layers) of the strongest intensity fall along depth, after a 7.9 um Gaussian; parabolic refinement."""
    s = nd.gaussian_filter(v, p["surf"], output=np.float32)          # no extra float copy of v
    dl = np.empty_like(s)                                             # -d/dz, as -np.gradient(s, axis=0)
    dl[1:-1] = s[:-2]; dl[1:-1] -= s[2:]; dl[1:-1] *= 0.5
    dl[0] = s[0] - s[1]; dl[-1] = s[-2] - s[-1]; del s
    D = dl.shape[0]; i = np.clip(dl.argmax(0), 1, D - 2)
    g = lambda k: np.take_along_axis(dl, k[None], 0)[0]
    y0, y1, y2 = g(i - 1), g(i), g(i + 1); den = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / den, 0.0)
    return i + np.clip(np.nan_to_num(off), -1, 1)


def smooth_down(down, cell, med, lo, hi, D):
    """Face per column: cell average, median over med cells, interpolated back, rounded and kept inside the volume."""
    sm = cv2.resize(down.astype(np.float32), (max(1, down.shape[1] // cell), max(1, down.shape[0] // cell)), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(nd.median_filter(sm, med), down.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return np.clip(np.rint(sm).astype(int), lo, D - 1 - hi)


def face(v, p):
    """Layer index of the written face per column, and the extent (lo, hi) of the hard 32 um band around it
    (the face is kept that far inside the volume; the band itself is only used by the controls)."""
    nb = p["nb"]; hi = nb // 2; lo = nb - 1 - hi
    return smooth_down(down_surface(v, p), p["cell05"], 7, lo, hi, v.shape[0]), lo, hi


def depth_weights(k05, D, dz, sigma_um=SIGMA_Z_UM, shift_um=SHIFT_UM):
    """Normal depth weight (D, H, W) centred shift_um past the face k05 (layers)."""
    lay = np.arange(D, dtype=np.float32)[:, None, None]
    return np.exp(-((lay - k05 - shift_um / dz) ** 2) / (2 * (sigma_um / dz) ** 2)).astype(np.float32)


# ---------------------------------------------------------------- operators and features
def operators(p, r=None, sig=None):
    """{name: function of one float32 layer} for disk radius r (px) and derivative scale sig (px)."""
    r = max(1, round(R_UM / p["px"])) if r is None else r; sig = p["sig"] if sig is None else sig
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    k0, k1, kw = _gk(sig, 0), _gk(sig, 1), _gk(WJ_UM / p["px"], 0)
    gx = lambda x: cv2.sepFilter2D(x, -1, k1, k0, borderType=B); gy = lambda x: cv2.sepFilter2D(x, -1, k0, k1, borderType=B)
    w = lambda x: cv2.sepFilter2D(x, -1, kw, kw, borderType=B)

    def j2(x):
        a, b = gx(x), gy(x); jxx, jyy, jxy = w(a * a), w(b * b), w(a * b)
        return np.sqrt(np.maximum((jxx + jyy - np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)) / 2, 0))
    return {"spex": lambda x: cv2.morphologyEx(x, cv2.MORPH_CLOSE, K) - cv2.morphologyEx(x, cv2.MORPH_OPEN, K),
            "spex+": lambda x: cv2.morphologyEx(x, cv2.MORPH_TOPHAT, K), "spex-": lambda x: cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, K),
            "grex": lambda x: np.sqrt(gx(x) ** 2 + gy(x) ** 2), "igrex": j2}


def exceed(y, img, q=Q):
    """Events of one layer: amplitude y above its q-th percentile over the non-empty pixels of the layer img."""
    nz = img > 0
    return y > (np.percentile(y[nz], q) if nz.sum() > 1000 else np.inf)


def maps(v, px, dz, which=OPS):
    """Maps of the features in `which` (keys of OPS) for one volume v (D, H, W), float32."""
    p = params(px, dz); ops = operators(p); w = depth_weights(face(v, p)[0], v.shape[0], dz)
    use = np.nonzero(w.reshape(v.shape[0], -1).max(1) > 1e-3)[0]                 # layers that carry weight somewhere
    acc = {m: np.zeros(v.shape[1:], np.float32) for m in which}
    for L in use:
        for m in which:
            acc[m] += exceed(ops[m](v[L]), v[L]) * w[L]
    den = np.maximum(w[use].sum(0), 1e-6)
    return {m: pool(a / den, p) for m, a in acc.items()}


def laws_responses(volume):
    """Yield (name, R) for the 27 masks M_abc = a (x) b (x) c of L3, E3, S3: a along x, b along y, c along depth;
    name = a + b + c.  R = volume * M, reflect borders, float32."""
    v = volume.astype(np.float32)
    for c, kc in LAWS3.items():
        vz = nd.convolve1d(v, kc, axis=0, mode="reflect")
        for b, kb in LAWS3.items():
            vzy = nd.convolve1d(vz, kb, axis=1, mode="reflect")
            for a, ka in LAWS3.items():
                yield a + b + c, nd.convolve1d(vzy, ka, axis=2, mode="reflect")


def laws_events(v, k05, qs=(Q,)):
    """Event shares of the Laws masks, one volume per percentile in qs, summed over the 26 zero-sum masks, and the
    face on the raster of the masks (volume averaged by LAWS_AVG in-plane)."""
    S = LAWS_AVG; H, W = v.shape[1:]; vs = np.stack([cv2.resize(x, (W // S, H // S), interpolation=cv2.INTER_AREA) for x in v]); nz = vs > 0
    E = np.zeros((len(qs),) + vs.shape, np.float32)
    for name, R in laws_responses(vs):
        if name == "LLL":
            continue
        R = np.abs(R)
        th = np.array([np.percentile(x[m], qs) if m.sum() > 100 else np.full(len(qs), np.inf) for x, m in zip(R, nz)], np.float32)
        for i in range(len(qs)):
            E[i] += nd.uniform_filter((R > th[:, i, None, None]).astype(np.float32), size=(3, 9, 9), mode="reflect")
    return E, k05[S // 2::S, S // 2::S][:vs.shape[1], :vs.shape[2]]


def lex(v, px, dz):
    """LEX map of one volume."""
    p = params(px, dz); E, kf = laws_events(v, face(v, p)[0]); w = depth_weights(kf, v.shape[0], dz)
    return pool(cv2.resize((E[0] * w).sum(0) / np.maximum(w.sum(0), 1e-6), v.shape[:0:-1], interpolation=cv2.INTER_LINEAR), p)


def G_layer(img, p):
    """Local root-mean-square gradient of one layer: Gaussian derivatives (sigma 4 um), Gaussian window (160 um)."""
    img = img.astype(np.float32); k0, k1, kw = _gk(p["sig"], 0), _gk(p["sig"], 1), _gk(p["win"], 0)
    gy = cv2.sepFilter2D(img, -1, k0, k1, borderType=B); gx = cv2.sepFilter2D(img, -1, k1, k0, borderType=B)
    return np.sqrt(cv2.sepFilter2D(gx * gx + gy * gy, -1, kw, kw, borderType=B))


def grms(v, px, dz):
    """GRMS map of one volume: mean of the strongest layers of each column."""
    p = params(px, dz); top = np.full((p["ntop"],) + v.shape[1:], -1.0, np.float32)
    for x in v:                                                     # running largest values, one layer in memory
        g = G_layer(x, p); i = top.argmin(0)
        np.put_along_axis(top, i[None], np.maximum(np.take_along_axis(top, i[None], 0), g[None]), 0)
    return top.mean(0)


def features(v, px, dz):
    """All seven maps of one volume, keyed as in NAME."""
    return {**maps(v, px, dz), "lex": lex(v, px, dz), "grms": grms(v, px, dz)}


# ---------------------------------------------------------------- labelled tiles and scores
def tiles(grid="79"):
    """(case, tile) of the Scroll 1 tiles: 7.91 um (grid "79"), 4.8 um ("L1") or 2.4 um ("L0")."""
    ds = TILES.glob(S1 + "_*/t*/vol79.npy") if grid == "79" else (HIRES / grid).glob(S1 + "_*/t*/vol.npy")
    return [(d.parent.parent.name, d.parent.name) for d in sorted(ds)]


def load(grid, case, tile):
    """volume (uint8), ink label, supervised area, in-plane pitch, layer pitch (um)."""
    if grid == "79":
        d = TILES / case / tile; pad = 24                           # the label rasters carry a margin of 24 px
        ink, sup = (cv2.imread(str(d / f"{n}79_pad.png"), 0)[pad:-pad, pad:-pad] > 127 for n in ("inklabels", "supervision"))
        return np.load(d / "vol79.npy"), ink, sup, 7.91, 7.91
    d = HIRES / grid / case / tile
    ink = cv2.imread(str(d / "ink.png"), 0) > 127; sup = cv2.imread(str(d / "sup.png"), 0) > 127
    return np.load(d / "vol.npy"), ink, sup, (4.8 if grid == "L1" else 2.4), 2.4


def scored(ink, sup, px):
    """Supervised pixels without the band of EDGE_UM on both sides of every label edge."""
    b = max(1, round(EDGE_UM / px))
    return sup & ~(nd.binary_dilation(ink, iterations=b) & ~nd.binary_erosion(ink, iterations=b))


def setup(grid, case, tile):
    """float32 volume, ink, supervised area, scored area, parameters, face, and the extent (lo, hi) of the hard band."""
    v, ink, sup, px, dz = load(grid, case, tile); v = v.astype(np.float32); p = params(px, dz)
    return (v, ink, sup, scored(ink, sup, px), p) + face(v, p)


def auc(score, lab):
    """Probability that an ink pixel has the higher score (area under the ROC curve)."""
    n1 = lab.sum(); n0 = len(lab) - n1
    if not n1 or not n0:
        return float("nan")
    r = rankdata(score)
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mcc(pm, y):
    """Matthews correlation coefficient of a binary map pm against labels y."""
    tp = float((pm & y).sum()); tn = float((~pm & ~y).sum()); fp = float((pm & ~y).sum()); fn = float((~pm & y).sum())
    d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)); return (tp * tn - fp * fn) / d if d else 0.0
