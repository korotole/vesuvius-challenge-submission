#!/usr/bin/env python3
"""Figures and table rows of the article, written to fig/.

  python figures.py tiles               from results/ and the tile maps of `tiles.py base`:
      fig_face, fig_operators, fig_scoring      method figures (one tile)
      fig_box, fig_tiles, fig_corr              per-tile AUC, tiles of the eight segments, correlation
      fig_sweep                                         sweeps of `tiles.py sweep`
      tiletable.tex, segtable.tex, restable.tex,            rows of the segment tables, of the resolution table and of
        revealtable.tex                                     "what each feature reveals"
      docs/img/tiles.png                               the tile figure for the README
  python figures.py segments <out>      from the whole-segment maps of `segments.py --out <out>`:
      results/segments.json, seg_<id>.jpg and segappendix.tex (Appendix A); run `tiles` afterwards for segtable.tex
  python figures.py other <out>         from the maps of the pieces of data/other.json (scripts/prep_other.py, segments.py):
      other_<name>.jpg and otherappendix.tex (Appendix B)
  python figures.py fusion <fusion output of the earlier study for the segment> <folder with <name>/pred.png>:
      fig_fusion.pdf (Appendix B)
"""
import json
import sys
import zlib
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as nd
from matplotlib.patches import Rectangle

import features as SX

OUT, REPO = SX.OUT, SX.REPO
FIG = Path(__file__).resolve().parent / "fig"
S1 = SX.S1
ORANGE, INK = "#eb6834", "#1a1a1a"
COLS = ["spex", "spex+", "spex-", "grex", "igrex", "lex", "grms"]
LAB = {"spex": "SPEX", "spex+": "SPEX$^+$", "spex-": "SPEX$^-$", "grex": "GREX", "igrex": "IGREX", "lex": "LEX", "grms": "GRMS"}
COL = {"spex": "#1baf7a", "spex+": "#7fd1b0", "spex-": "#8e5bd0", "grex": "#2a78d6", "igrex": "#7fb2ea", "lex": "#d9a400", "grms": "#9a9a9a"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


GREEN = "#1baf7a"


def pct(a, m=None):
    """Image scaled to its 1st-99th percentile (inside the mask m), in [0, 1]."""
    a = np.asarray(a, np.float32); lo, hi = np.percentile(a[m] if m is not None else a, [1, 99])
    o = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    if m is not None:
        o[~m] = 0
    return o


def off(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)


def scalebar(ax, um_per_px, mm, gap_pt=3.0, h_pt=3.2, fs=6.5):
    """Scale bar below the image, from its left edge: two halves (filled | outlined) and the label "<mm> mm".
    Call after the layout is final; um_per_px is the pitch of the data pixels of the image."""
    fig = ax.figure; x0, x1 = ax.get_xlim(); frac = mm * 1000.0 / um_per_px / abs(x1 - x0)
    hin = ax.get_position().height * fig.get_figheight(); gap, h = gap_pt / 72 / hin, h_pt / 72 / hin; y = -gap - h
    kw = dict(transform=ax.transAxes, clip_on=False, lw=0.6, edgecolor=INK)
    ax.add_patch(Rectangle((0, y), frac / 2, h, facecolor=INK, **kw)); ax.add_patch(Rectangle((frac / 2, y), frac / 2, h, facecolor="white", **kw))
    ax.text(frac + 0.02, y + h / 2, f"{mm:g} mm", transform=ax.transAxes, fontsize=fs, color=INK, va="center", ha="left", clip_on=False)


def tiles():
    return [r for r in json.loads((REPO / "results" / "tiles.json").read_text()) if r["grid"] == "79" and r["case"].startswith(S1)]


def maps_of(r):
    return dict(np.load(OUT / "tile_maps" / f"{r['case']}__{r['tile']}.npz"))


def fig_box(R):
    segs = sorted({r["case"] for r in R})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1, 1.5]})
    data = [[r[m]["auc"] for r in R] for m in COLS]
    bp = a.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops={"color": "k", "lw": 1},
                   whiskerprops={"color": "#555", "lw": 0.6}, capprops={"color": "#555", "lw": 0.6})
    rng = np.random.default_rng(0)
    for i, (m, bx) in enumerate(zip(COLS, bp["boxes"])):
        bx.set_facecolor(COL[m]); bx.set_alpha(0.8); bx.set_edgecolor("#555"); bx.set_linewidth(0.6)
        a.scatter(i + 1 + rng.uniform(-0.2, 0.2, len(data[i])), data[i], s=2.5, color="#333", lw=0, alpha=0.6, zorder=3)
    a.axhline(0.5, color="#8a8a85", lw=0.6, ls=":"); a.set_xticks(range(1, len(COLS) + 1), [LAB[m] for m in COLS], fontsize=6.5, rotation=30, ha="right", rotation_mode="anchor")
    a.set_ylabel("per-tile AUC vs human label"); a.set_title("(a) 80 tiles", fontsize=8)
    w = 0.12; x = np.arange(len(segs))
    for j, m in enumerate(COLS):
        b.bar(x + (j - (len(COLS) - 1) / 2) * w, [np.mean([r[m]["auc"] for r in R if r["case"] == s]) for s in segs], w * 0.92, color=COL[m], label=LAB[m])
    b.axhline(0.5, color="#333", lw=0.8, ls=":"); b.set_ylim(0.45, 0.9); b.set_xticks(x, [s.split("_")[1] for s in segs], rotation=40, ha="right", fontsize=6)
    b.set_title("(b) mean per segment", fontsize=8, pad=14); b.legend(frameon=False, fontsize=6, ncol=7, loc="lower center", bbox_to_anchor=(0.5, 0.98), columnspacing=0.8, handlelength=1)
    fig.tight_layout(); fig.savefig(FIG / "fig_box.pdf", bbox_inches="tight"); plt.close(fig)


RGB = ["spex", "igrex", "lex"]     # composite: of the triples with one map per operator family, the highest AUC of the channel sum (0.785)


def composite_choice(R):
    """The triple of maps shown as the colour composite of fig_tiles: one map from each of three operator families
    (morphological, gradient, Laws masks, GRMS), the triple whose channel sum has the highest mean AUC."""
    import itertools
    fam = {"spex": 0, "spex+": 0, "spex-": 0, "grex": 1, "igrex": 1, "lex": 2, "grms": 3}
    trip = [t for t in itertools.combinations(COLS, 3) if len({fam[m] for m in t}) == 3]; sc = {t: [] for t in trip}
    for r in R:
        z = maps_of(r); ink, sup = z["lab"].astype(bool), z["sup"].astype(bool); ok = SX.scored(ink, sup, 7.91)
        x = {m: z[m][ok].astype(np.float32) for m in COLS}
        for t in trip:
            sc[t].append(SX.auc(x[t[0]] + x[t[1]] + x[t[2]], ink[ok]))
    best = max(trip, key=lambda t: np.mean(sc[t])); print("composite:", [LAB[m] for m in best], round(float(np.mean(sc[best])), 3))
    assert list(best) == RGB, best


def fig_tiles(R):
    """Per segment the tile with the most ink of each: label, depth projections, every map and the composite."""
    segs = sorted({r["case"] for r in R}); cols = [max((r for r in R if r["case"] == g), key=lambda r: r["ink_px"]) for g in segs]
    rows = ["label", "mean", "max"] + COLS + ["rgb"]
    name = {"label": "ink label", "mean": "mean over depth", "max": "max over depth", "rgb": "composite", **LAB}
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(0.8 * len(cols) + 0.3, 0.8 * len(rows) + 0.2), gridspec_kw={"hspace": 0.04, "wspace": 0.04})
    for c, r in enumerate(cols):
        z = maps_of(r); sup = z["sup"].astype(bool); lab = z["lab"].astype(bool); v = SX.load("79", r["case"], r["tile"])[0].astype(np.float32)
        im = {"label": np.where(sup, lab * 1.0, 0.5), "mean": pct(v.mean(0)), "max": pct(v.max(0)), "rgb": np.dstack([z[m] for m in RGB]).astype(np.float32) / 255,
              **{m: z[m] / 255.0 for m in COLS}}
        for i, m in enumerate(rows):
            a = axs[i, c]; off(a); a.imshow(im[m], cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            if m != "label":
                a.contour(lab & sup, [0.5], colors=[ORANGE], linewidths=0.3)
            if m in r:
                a.text(0.03, 0.03, f"{r[m]['auc']:.2f}", transform=a.transAxes, fontsize=5, color="white", bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=1))
            if c == 0:
                a.set_ylabel(name[m], fontsize=6)
        axs[0, c].set_title(f"{r['case'].split('_')[1]}\n{r['tile']}", fontsize=5, pad=2)
    fig.subplots_adjust(left=0.06, right=1, top=0.97, bottom=0.01); scalebar(axs[-1, 0], 7.91, 1)
    fig.savefig(FIG / "fig_tiles.pdf", bbox_inches="tight", dpi=250)
    fig.savefig(REPO / "docs" / "img" / "tiles.png", bbox_inches="tight", dpi=200); plt.close(fig)


def fig_operators(R, case=S1 + "_20230702185753", tile="t01"):
    """Every operator on one layer of one tile: its output, its events, and the resulting map with the tile AUC."""
    v, ink, sup, px, dz = SX.load("79", case, tile); v = v.astype(np.float32); p = SX.params(px, dz)
    k05, lo, hi = SX.face(v, p); ops = SX.operators(p); lay = int(np.median(k05[sup])) + 1; img = v[lay]; H, W = img.shape
    r = next(q for q in R if q["case"] == case and q["tile"] == tile); z = maps_of(r)
    vs = np.stack([cv2.resize(x, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for x in v[lay - 2:lay + 3]]); amp = ev = 0
    for name, resp in SX.laws_responses(vs):                    # Laws masks on the averaged volume, read at the middle layer
        if name != "LLL":
            q = np.abs(resp[2]); amp = amp + q; ev = ev + (q > np.percentile(q, SX.Q))
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    cols = [("spex+", r"$W$", ops["spex+"](img)), ("spex-", r"$K$", ops["spex-"](img)), ("spex", r"$A_\mathrm{M}$", ops["spex"](img)),
            ("grex", r"$A_\mathrm{G}$", ops["grex"](img)), ("igrex", r"$A_\mathrm{J}$", ops["igrex"](img)), ("lex", r"$\Sigma_m |R_m|$", up(amp)),
            ("grms", r"$G$", SX.G_layer(img, p))]
    fig, axs = plt.subplots(3, len(cols) + 1, figsize=(7.2, 3.15), gridspec_kw={"hspace": 0.2, "wspace": 0.04})
    lab = ink & sup
    for row, (im, ttl) in enumerate(((pct(img), f"layer {lay}"), (pct(v.mean(0)), "mean over depth"), (pct(v.max(0)), "max over depth"))):
        a = axs[row, 0]; off(a); a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); a.set_title(ttl, fontsize=7, pad=2)
    axs[2, 0].contour(lab, [0.5], colors=[ORANGE], linewidths=0.35)
    scalebar(axs[2, 0], px, 1)
    for c, (k, sym, out) in enumerate(cols, start=1):
        a = axs[0, c]; a.imshow(pct(out), cmap="gray", interpolation="nearest"); a.contour(lab, [0.5], colors=[ORANGE], linewidths=0.35); off(a); a.set_title(f"{LAB[k]}\n{sym}", fontsize=7, pad=2)
        a = axs[1, c]; off(a)
        if k == "grms":
            a.imshow(np.where(sup, ink * 1.0, 0.5), cmap="gray", vmin=0, vmax=1, interpolation="nearest"); a.set_title("ink label", fontsize=7, pad=2)
        else:
            a.imshow(up(ev) if k == "lex" else SX.exceed(out, img), cmap="gray", interpolation="nearest"); a.contour(lab, [0.5], colors=[ORANGE], linewidths=0.35)
        a = axs[2, c]; a.imshow(z[k], cmap="gray", vmin=0, vmax=255, interpolation="nearest"); a.contour(lab, [0.5], colors=[ORANGE], linewidths=0.35); off(a)
        a.text(0.04, 0.04, f"{r[k]['auc']:.2f}", transform=a.transAxes, fontsize=5.5, color="white", bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=1))
    for row, t in enumerate(("operator output", "events", "map")):
        axs[row, 0].text(-0.08, 0.5, t, transform=axs[row, 0].transAxes, rotation=90, va="center", ha="right", fontsize=6.5)
    fig.savefig(FIG / "fig_operators.pdf", bbox_inches="tight", dpi=250); plt.close(fig)


def fig_face(case=S1 + "_20230702185753", tile="t01"):
    """How the written face is found: smoothed depth profile of one column, its fall, the per-column fall depth and
    the smoothed face over the tile."""
    v, ink, sup, px, dz = SX.load("79", case, tile); v = v.astype(np.float32); p = SX.params(px, dz); D = v.shape[0]
    sm = nd.gaussian_filter(v, p["surf"]); raw = SX.down_surface(v, p); k05, lo, hi = SX.face(v, p)
    y = int(np.argmax(ink.sum(1))); z = np.arange(D)
    cand = np.nonzero(ink[y] & (np.abs(raw[y] - k05[y]) < 0.75))[0]          # an inked column whose own fall depth lies at the smoothed face
    x = int(cand[len(cand) // 2])
    fall = np.zeros(D, np.float32); fall[1:-1] = (sm[:-2, y, x] - sm[2:, y, x]) / 2
    fig = plt.figure(figsize=(7.2, 3.3)); gs = fig.add_gridspec(2, 4, height_ratios=[1.5, 1], hspace=0.5, wspace=0.42)
    a = fig.add_subplot(gs[0, 0]); a.plot(z, v[:, y, x], color="#bbbbbb", lw=1, label="intensity"); a.plot(z, sm[:, y, x], color="k", lw=1.2, label="smoothed")
    a.axvline(raw[y, x], color=ORANGE, lw=1); a.set_xlabel("layer $z$"); a.set_ylabel("CT intensity"); a.set_title("(a) one column", fontsize=7); a.set_ylim(top=a.get_ylim()[1] * 1.22); a.legend(fontsize=5.5, frameon=False, ncol=2, loc="upper center", columnspacing=0.8, handlelength=1.2)
    b = fig.add_subplot(gs[0, 1], sharex=a); top = float(fall.max())
    zf = np.linspace(0, D - 1, 300); w = np.exp(-((zf - k05[y, x] - SX.SHIFT_UM / dz) ** 2) / (2 * (SX.SIGMA_Z_UM / dz) ** 2))
    b.fill_between(zf, 0, w * top, color=GREEN, alpha=0.3, lw=0); b.axhline(0, color="#999999", lw=0.5)
    b.plot(z, fall, color="k", lw=1.2); b.axvline(raw[y, x], color=ORANGE, lw=1)
    b.set_ylim(top=top * 1.75)
    b.text(raw[y, x] - 1, top * 1.7, "strongest\nfall", fontsize=5.5, color=ORANGE, ha="right", va="top")
    b.text(k05[y, x] + 2, top * 1.7, "depth\nweight", fontsize=5.5, color="#11805a", va="top")
    b.set_xlabel("layer $z$"); b.set_ylabel("intensity fall per layer"); b.set_title("(b) its fall along depth", fontsize=7)
    for i, (im, ttl) in enumerate(((raw, "(c) strongest fall"), (k05, r"(d) face depth $\ell(x,y)$"))):
        e = fig.add_subplot(gs[0, 2 + i]); m = e.imshow(im, cmap="viridis", vmin=np.percentile(raw, 2), vmax=np.percentile(raw, 98), interpolation="nearest"); off(e)
        e.axhline(y, color="w", lw=0.5, ls=":"); e.set_title(ttl, fontsize=7)
        if i == 0:
            scalebar(e, px, 1)
    cb = fig.colorbar(m, cax=e.inset_axes([1.05, 0, 0.05, 1])); cb.set_label("layer", fontsize=6.5); cb.ax.tick_params(labelsize=5.5)
    a.set_box_aspect(1); b.set_box_aspect(1)
    c = fig.add_subplot(gs[1, :3]); c.imshow(pct(sm[:, y, :]), cmap="gray", aspect="auto", interpolation="nearest")
    xs = np.arange(v.shape[2]); c0, sg = k05[y] + SX.SHIFT_UM / dz, SX.SIGMA_Z_UM / dz
    c.fill_between(xs, c0 - sg, c0 + sg, color=GREEN, alpha=0.4, lw=0, label=r"depth weight (centre $\pm\sigma_z$)")
    c.plot(xs, raw[y], ".", ms=1.5, color=ORANGE, label="strongest fall, per column"); c.plot(xs, k05[y], color="w", lw=0.9, label=r"face $\ell$ after smoothing", path_effects=[pe.withStroke(linewidth=1.9, foreground="k")])
    for q in np.ma.clump_unmasked(np.ma.masked_array(ink[y], ~ink[y])):
        c.axvspan(q.start, q.stop, ymin=1.03, ymax=1.08, color="k", lw=0, clip_on=False)
    c.axvline(x, color="w", lw=0.5, ls=":"); c.set_xlabel("x (px, 7.91 µm)"); c.set_ylabel("layer $z$"); c.set_title("(e) cross-section through one row", fontsize=7, pad=8)
    c.legend(fontsize=6, labelcolor="k", loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False)
    for ax in (a, b, c):
        ax.tick_params(labelsize=5.5); ax.xaxis.label.set_size(6.5); ax.yaxis.label.set_size(6.5)
    fig.savefig(FIG / "fig_face.pdf", bbox_inches="tight", dpi=250); plt.close(fig)


def fig_scoring(case=S1 + "_20230702185753", tile="t01", m="spex"):
    """How a map is scored: scoring mask, value histograms and ROC curve, Otsu threshold and MCC, shifted-label null."""
    z = maps_of({"case": case, "tile": tile}); x = z[m].astype(np.float32); ink, sup = z["lab"].astype(bool), z["sup"].astype(bool); PX = 7.91
    b = max(1, round(SX.EDGE_UM / PX)); edge = nd.binary_dilation(ink, iterations=b) & ~nd.binary_erosion(ink, iterations=b); ok = sup & ~edge
    auc = SX.auc(x[ok], ink[ok]); thr = cv2.threshold(z[m][sup].reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)[0]; pred = x > thr
    tp, tn, fp, fn = (float(v.sum()) for v in (pred & ink & ok, ~pred & ~ink & ok, pred & ~ink & ok, ~pred & ink & ok))
    mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    rng = np.random.default_rng(zlib.crc32((case + tile).encode())); sh = []          # the null of checks.py, shifts of 1-2 mm
    for d, t in zip(rng.uniform(1000, 2000, 99) / PX, rng.uniform(0, 2 * np.pi, 99)):
        sh.append((int(round(d * np.sin(t))), int(round(d * np.cos(t)))))
    null = []
    for dy, dx in sh:
        i2, o2 = np.roll(ink, (dy, dx), (0, 1)), np.roll(ok, (dy, dx), (0, 1)) & sup
        if i2[o2].sum() > 200 and (~i2[o2]).sum() > 200:
            null.append(SX.auc(x[o2], i2[o2]))
    null = np.array(null); pv = (1 + (null >= auc).sum()) / (len(null) + 1)
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 0.95), gridspec_kw={"wspace": 0.1, "width_ratios": [1, 1, 3.2, 3.2]})
    a = ax[0]; a.imshow(x, cmap="gray", interpolation="nearest"); a.contour(ink & sup, [0.5], colors=[ORANGE], linewidths=0.6); off(a); a.set_title("(a) map, label", fontsize=7); scalebar(a, PX, 1)
    ov = np.zeros(ink.shape + (3,), np.float32); ov[~sup] = (0.5, 0.5, 0.5); ov[ok & pred & ink] = (1, 1, 1); ov[ok & pred & ~ink] = (0.85, 0.2, 0.2); ov[ok & ~pred & ink] = (0.2, 0.45, 0.9)
    a = ax[1]; a.imshow(ov, interpolation="nearest"); off(a); a.set_title(f"(b) MCC {mcc:.2f}", fontsize=7)
    a = ax[2]; bins = np.linspace(0, 255, 41)
    a.hist(x[ok & ~ink], bins, density=True, color="#555555", alpha=0.7, label="papyrus"); a.hist(x[ok & ink], bins, density=True, color=ORANGE, alpha=0.7, label="ink")
    a.axvline(thr, color="k", lw=0.7, ls="--"); a.text(thr + 6, a.get_ylim()[1] * 0.9, "Otsu", fontsize=5.5)
    a.set_yticks([]); a.legend(fontsize=5.5, frameon=False, loc="center right"); a.set_title(f"(c) map values: AUC {auc:.2f}", fontsize=7)
    a = ax[3]; a.hist(null, np.linspace(0.2, 1.0, 33), color="#888888"); a.axvline(auc, color=ORANGE, lw=1); a.axvline(0.5, color="k", lw=0.5, ls=":")
    a.set_yticks([]); a.set_title(f"(d) AUC of shifted labels: $p$ = {pv:.2f}", fontsize=7)
    a.text(auc - 0.03, a.get_ylim()[1] * 0.82, "true\nlabel", fontsize=5.5, color=ORANGE, ha="right")
    for a in (ax[2], ax[3]):
        a.tick_params(labelsize=5.5, pad=1.5)
    fig.savefig(FIG / "fig_scoring.pdf", bbox_inches="tight", dpi=250); plt.close(fig)
    print("scoring figure:", case, tile, "AUC", round(auc, 3), "MCC", round(float(mcc), 3), "p", round(float(pv), 3), "null mean", round(float(null.mean()), 3))


def fig_sweep():
    """One setting changed at a time, every feature read at the face: centre and width of the depth weight, and
    the pooling box."""
    J = json.loads((REPO / "results" / "sweep.json").read_text()); res = J["tiles"]; S = J["summary"]; segs = sorted({r["case"] for r in res}); PX = 7.91
    kinds = COLS[:-1]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.1), gridspec_kw={"wspace": 0.32})
    for kind in kinds:
        sh = [int(k) for k in S[kind]["shift"]]
        Q = np.array([[np.mean([r[kind]["shift"][str(o)] for r in res if r["case"] == g]) for o in sh] for g in segs])
        if kind == "spex":
            a.fill_between(sh, Q.min(0), Q.max(0), color=COL[kind], alpha=0.18, lw=0)
        a.plot(sh, Q.mean(0), "-o", ms=2, lw=1, color=COL[kind], label=LAB[kind])
        print(kind, "best centre per segment (um):", [sh[i] for i in Q.argmax(1)])
        sg = S[kind]["sigma"]; b.plot([int(k) for k in sg], list(sg.values()), "-o", ms=2, lw=1, color=COL[kind])
        bx = S[kind]["box"]; c.plot([int(k) * PX for k in bx], list(bx.values()), "-o", ms=2, lw=1, color=COL[kind])
    a.axhline(0.5, ls=":", c="k", lw=0.7); a.axvline(SX.SHIFT_UM, c="k", lw=0.6); a.set_xlabel("centre of the depth weight from the face (µm)"); a.set_ylabel("mean per-tile AUC")
    a.legend(fontsize=5.5, frameon=False, ncol=2, loc="lower center", columnspacing=0.8, handlelength=1.2); a.set_title("(a) depth", fontsize=8)
    b.axvline(SX.SIGMA_Z_UM, c="k", lw=0.6); b.set_xscale("log"); b.set_xticks([8, 12, 20, 28, 40, 64], [8, 12, 20, 28, 40, 64]); b.minorticks_off()
    b.set_xlabel(r"width $\sigma_z$ (µm)"); b.set_title("(b) width of the depth weight", fontsize=8)
    c.axvline(41 * PX, c="k", lw=0.6); c.set_xscale("log"); c.set_xticks([int(k) * PX for k in bx], [f"{int(k) * PX:.0f}" for k in bx]); c.minorticks_off()
    c.set_xlabel("pooling box (µm)"); c.set_title("(c) pooling", fontsize=8)
    for ax in fig.axes:
        ax.tick_params(labelsize=5.5); ax.xaxis.label.set_size(6.5); ax.yaxis.label.set_size(6.5)
    fig.savefig(FIG / "fig_sweep.pdf", bbox_inches="tight"); plt.close(fig)


def fig_segment_pages(d, scale=6):
    """Appendix: one page per whole segment (prediction, colour composite, mean and maximum over depth, SPEX, GREX, LEX,
    GRMS) as fig/seg_<id>.jpg, and fig/segappendix.tex with the figure environments.  Portrait segments: 4 x 2
    panels; landscape: 2 x 4."""
    panels = [("pred", "community prediction (ink bright)"), ("rgb", "composite: red SPEX, green LEX, blue GRMS"), ("meanz", "mean over depth"),
              ("maxz", "max over depth"), ("spex", "SPEX"), ("grex", "GREX"), ("lex", "LEX"), ("grms", "GRMS")]
    names = sorted(q.name for q in Path(d).iterdir() if (q / "scores.json").exists() and all((q / f"{m}.png").exists() for m in ("spex", "grex", "lex", "grms")))
    tex = []
    for n in names:
        sc = json.loads((Path(d) / n / "scores.json").read_text()); im = {}
        for m in ("pred", "meanz", "maxz", "spex", "grex", "lex", "grms"):
            x = cv2.imread(str(Path(d) / n / f"{m}.png"), 0); H, W = x.shape
            im[m] = cv2.resize(x, (W // scale, H // scale), interpolation=cv2.INTER_AREA)
        im["rgb"] = np.dstack([im["spex"], im["lex"], im["grms"]])
        asp = H / W; nc, nr = (4, 2) if asp >= 1 else (2, 4)
        pw = min(7.1 / nc, 8.6 / (nr * asp)); fig, axs = plt.subplots(nr, nc, figsize=(pw * nc, pw * asp * nr + 0.22 * nr), gridspec_kw={"hspace": 0.09, "wspace": 0.03})
        for a, (m, ttl) in zip(axs.ravel(), panels):
            a.imshow(im[m], cmap="gray", vmin=0, vmax=255, interpolation="lanczos"); a.axis("off"); a.set_title(ttl + (f"   AUC {sc[m]:.2f}" if m in sc else ""), fontsize=6.5, pad=2)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.975, bottom=0.03)
        for r in range(nr):
            scalebar(axs[r, 0], 7.91 * scale, 10)
        sid = n.split("_")[1]; fig.savefig(FIG / f"seg_{sid}.jpg", dpi=300, pil_kwargs={"quality": 87}); plt.close(fig)
        tex.append("\\begin{figure}[p]\\centering\n\\includegraphics[width=\\linewidth,height=0.9\\textheight,keepaspectratio]{\\fig/seg_%s.jpg}\n"
                   "\\caption{Segment %s, $%.0f\\times%.0f$\\,mm, at $7.91\\mu$m (shown at $1/%d$; scale bars $10$\\,mm). Community prediction, colour composite of three methods, mean and maximum of the CT intensity over depth, and the maps of \\SAXM, \\SAXG, \\SAXL\\ and \\GRMS{}, each scaled to its own 1st--99th percentile inside the mask; AUC against the prediction in the panel titles.}\n\\end{figure}\n"
                   % (sid, sid, W * 7.91 / 1000, H * 7.91 / 1000, scale))
        print("page", sid, (H, W))
    tex[0] = tex[0].replace("[p]\\centering", "[!h]\\centering\\vspace{1.5cm}").replace("0.9\\textheight", "0.8\\textheight")     # the first page also holds the heading
    (FIG / "segappendix.tex").write_text("\n".join(tex))


def fig_other_pages(d):
    """Appendix B: one page per segment of data/other.json from the maps of segments.py in <d>/<name>/, as
    fig/other_<name>.jpg, and fig/otherappendix.tex: prediction, composite, depth projections, SPEX, GREX, LEX, GRMS.
    Boxes marked by hand with scripts/mark_regions.py (data/other_boxes.json) are drawn, numbered, on every panel."""
    title = {"pred": "published prediction", "rgb": "red SPEX, green LEX, blue GRMS", "meanz": "mean over depth", "maxz": "max over depth",
             "spex": "SPEX", "grex": "GREX", "lex": "LEX", "grms": "GRMS"}
    tex = []; bf = REPO / "data" / "other_boxes.json"; marked = json.loads(bf.read_text()) if bf.exists() else {}
    for e in json.loads((REPO / "data" / "other.json").read_text()):
        n = e["name"]; q = Path(d) / n; meta = json.loads((q / "meta.json").read_text())
        H, W = cv2.imread(str(q / "spex.png"), 0).shape; scale = max(1, round(max(H, W) / 1500))
        im = {m: cv2.resize(cv2.imread(str(q / f"{m}.png"), 0), (W // scale, H // scale), interpolation=cv2.INTER_AREA) for m in title if m != "rgb"}
        im["rgb"] = np.dstack([im["spex"], im["lex"], im["grms"]])
        asp = H / W; nc, nr = (4, 2) if asp >= 1 else (2, 4)
        pw = min(7.1 / nc, 8.4 / (nr * asp)); fig, axs = plt.subplots(nr, nc, figsize=(pw * nc, pw * asp * nr + 0.22 * nr), gridspec_kw={"hspace": 0.09, "wspace": 0.03})
        w, h = W // scale, H // scale; boxes = [(x0 * w, y0 * h, x1 * w, y1 * h) for x0, y0, x1, y1 in marked.get(n, [])]
        for a, m in zip(axs.ravel(), title):
            a.imshow(im[m], cmap="gray", vmin=0, vmax=255, interpolation="lanczos"); a.axis("off"); a.set_title(title[m], fontsize=6.5, pad=2)
            for k, (x0, y0, x1, y1) in enumerate(boxes, 1):
                a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#00e5ff", lw=0.5))
                a.text(x0, y0 - 2, str(k), color="#00e5ff", fontsize=4.5, va="bottom", ha="left")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.975, bottom=0.03)
        for r in range(nr):
            scalebar(axs[r, 0], 7.91 * scale, 10)
        fig.savefig(FIG / f"other_{n}.jpg", dpi=min(600, int(W / scale / pw) + 1), pil_kwargs={"quality": 85}); plt.close(fig)
        what = ("PHerc.~%s, segment %s, $%.0f\\times%.0f$\\,mm, scanned at $%.2f\\mu$m. Published ink prediction (ink bright), colour composite (red \\SAXM, green \\SAXL, blue \\GRMS), "
                "mean and maximum of the CT intensity over depth, and the maps of \\SAXM, \\SAXG, \\SAXL\\ and \\GRMS{}" % (e["sample"].replace("PHerc", ""), e["segment"].split("-")[0], *meta["size_mm"], meta["native_pitch_um"]))
        what += ". Numbered boxes: places where we saw shapes that could be parts of letters. The panels are" if boxes else ","
        tex.append("\\begin{figure}[p]\\centering\n\\includegraphics[width=\\linewidth,height=0.88\\textheight,keepaspectratio]{\\fig/other_%s.jpg}\n\\caption{%s each scaled to its 1st--99th percentile inside the mask (shown at $1/%d$; scale bars $10$\\,mm).}\n\\label{fig:other%s}\n\\end{figure}\n"
                   % (n, what, scale, n.split("_")[-1]))
        print("page", n, (H, W), "scale", scale)
    (FIG / "otherappendix.tex").write_text("\n".join(tex))


def fig_fusion(fusion, maps, seg="20250919131642"):
    """fig_fusion.pdf: PHerc. 0009B segment `seg`: published prediction, and the fusion map of our earlier texture
    study (LTE + WAV + LRE, code at doi 10.5281/zenodo.24392114, full_segment_all10.py) in its shallow, middle and deep
    depth band above its adaptive threshold.  fusion: output folder of that code for the segment; maps: folder with
    <name>/pred.png of the segment."""
    R = json.loads((Path(fusion) / "results.json").read_text())["settings"]; pred = cv2.imread(str(Path(maps) / f"PHerc0009B_{seg}" / "pred.png"), 0)
    ims = [(pred, "published prediction")]
    for band in ("shallow", "middle", "deep"):
        z0, z1 = R[band]["layers"]; g = cv2.imread(str(Path(fusion) / "maps" / f"fusion_{band}_l{z0}_{z1}_gray.png"), 0)
        ims.append((np.where((g >= R[band]["methods"]["fusion"]["T_s"]) & (pred > 0), g, 0), f"fusion, {band} band (layers {z0}--{z1})"))
    H, W = pred.shape; fig, axs = plt.subplots(1, 4, figsize=(7.2, 7.2 / 4 * H / W + 0.35), gridspec_kw={"wspace": 0.03})
    for k, (ax, (a, ttl)) in enumerate(zip(axs, ims)):
        ax.imshow(cv2.resize(a, (W // 3, H // 3), interpolation=cv2.INTER_AREA), cmap="gray", vmin=0, vmax=255 if k == 0 else 130, interpolation="lanczos"); ax.axis("off"); ax.set_title(ttl, fontsize=6.5, pad=2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.965, bottom=0.035); scalebar(axs[0], 7.91 * 3, 10)
    fig.savefig(FIG / "fig_fusion.pdf", dpi=300); plt.close(fig)


def vcell(v, lo, hi, fmt):
    """LaTeX table cell with a viridis background, v scaled between lo and hi; white text on the dark half."""
    r, g, b, _ = plt.cm.viridis((v - lo) / (hi - lo + 1e-9)); txt = fmt.format(v)
    return f"\\cellcolor[rgb]{{{r:.3f},{g:.3f},{b:.3f}}}" + (f"\\textcolor{{white}}{{{txt}}}" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else txt)


def tab_segments():
    """Rows of the two segment tables.  tiletable.tex: per labelled segment the mean AUC and Otsu MCC of its ten tiles
    (colours scaled within each block).  segtable.tex: whole segments against the community prediction."""
    R = tiles(); W = json.loads((REPO / "results" / "segments.json").read_text()); keys = COLS
    val = {k: {g: [np.mean([r[m][k] for r in R if r["case"] == g]) for m in COLS] for g in sorted({r["case"] for r in R})} for k in ("auc", "mcc_otsu")}
    rng = {k: (min(map(min, d.values())), max(map(max, d.values()))) for k, d in val.items()}
    block = lambda k, vs, f: " & ".join(vcell(v, *rng[k], f) for v in vs)
    (FIG / "tiletable.tex").write_text("\n".join(f"{g.split('_')[1]} & {block('auc', val['auc'][g], '{:.3f}')} & & {block('mcc_otsu', val['mcc_otsu'][g], '{:.2f}')} \\\\" for g in val["auc"]) + "\n")
    wv = {b: {n: [W[n][k + e] for k in keys] for n in sorted(W)} for b, e in (("auc", ""), ("mcc", ".mcc"))}
    for b in wv:
        wv[b]["mean"] = list(np.mean(list(wv[b].values()), 0)); rng[b] = (min(map(min, wv[b].values())), max(map(max, wv[b].values())))
    line = lambda n, ink: f"{n.split('_')[-1]} & {ink} & {block('auc', wv['auc'][n], '{:.3f}')} & & {block('mcc', wv['mcc'][n], '{:.2f}')} \\\\"
    rows = [line(n, f"{W[n]['ink_share']:.2f}") for n in sorted(W)] + ["\\midrule", line("mean", "")]
    (FIG / "segtable.tex").write_text("\n".join(rows) + "\n")


def tab_resolution():
    """restable.tex: mean per-tile AUC of the features of features.OPS at 7.91, 4.8 and 2.4 um (all tiles of tiles.json)."""
    R = json.loads((REPO / "results" / "tiles.json").read_text()); name = lambda m: LAB[m].replace("$^+$", "$^{+}$").replace("$^-$", "$^{-}$")
    mean = lambda g, m: np.mean([r[m]["auc"] for r in R if r["grid"] == g])
    print("tiles per sampling:", {g: sum(r["grid"] == g for r in R) for g in ("79", "L1", "L0")})
    (FIG / "restable.tex").write_text("\n".join(("\\quad " if m in ("spex+", "spex-") else "") + f"{name(m)} & " + " & ".join(f"{mean(g, m):.3f}" if any(r["grid"] == g for r in R) else "--" for g in ("79", "L1", "L0")) + " \\\\" for m in SX.OPS) + "\n")


def reveal(R):
    """Per feature the highest quarter of its map inside the scored area of a tile: share of the ink it holds, share
    of ink among its pixels, and the ink that no other feature holds.  Means over the tiles.  Also the mean
    correlation of the maps inside the supervised area."""
    rows = {k: [] for k in COLS}; C = []
    for z in map(maps_of, R):
        ink, sup = z["lab"].astype(bool), z["sup"].astype(bool); ok = SX.scored(ink, sup, 7.91); y = ink[ok]
        top = np.stack([z[m][ok] >= np.percentile(z[m][ok], 75) for m in COLS]); n = top.sum(0)
        C.append(np.corrcoef(np.stack([z[m][sup].astype(np.float32) for m in COLS])))
        for i, m in enumerate(COLS):
            rows[m].append((float((top[i] & y).sum() / y.sum()), float((top[i] & y).sum() / max(top[i].sum(), 1)), float((top[i] & (n == 1) & y).sum() / y.sum())))
    return {k: [float(np.mean([x[i] for x in v])) for i in range(3)] for k, v in rows.items()}, np.mean(C, 0)


def tab_reveal(R):
    """revealtable.tex (what each feature reveals) and fig_corr.pdf (correlation of the maps)."""
    S, C = reveal(R); pc = lambda v: f"{100 * v:.0f}"
    rows = [f"{LAB[m].replace('$^+$', '$^{+}$').replace('$^-$', '$^{-}$')} & " + " & ".join(pc(v) for v in S[m]) + " \\\\" for m in COLS]
    (FIG / "revealtable.tex").write_text("\n".join(rows) + "\n")
    n = len(COLS); M = np.where(np.tri(n, k=-1, dtype=bool), C, np.nan)[1:, :-1]
    fig, ax = plt.subplots(figsize=(3.0, 2.5)); im = ax.imshow(M, cmap="viridis", vmin=0.45, vmax=1.0)
    for i in range(n - 1):
        for j in range(i + 1):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="w" if M[i, j] < 0.8 else "k")
    ax.set_xticks(range(n - 1), [LAB[m] for m in COLS[:-1]], rotation=45, ha="right", rotation_mode="anchor"); ax.set_yticks(range(n - 1), [LAB[m] for m in COLS[1:]])
    ax.tick_params(labelsize=6.5, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("correlation", fontsize=6.5); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
    fig.savefig(FIG / "fig_corr.pdf", bbox_inches="tight"); plt.close(fig)
    for k, v in S.items():
        print(f"{k:8} ink reached {v[0]:.3f}  precision {v[1]:.3f}  only this map {v[2]:.3f}")


def segment_scores(d):
    """results/segments.json from the scores.json of segments.py in <d>/<segment>/."""
    keys = ("spex", "spex+", "spex-", "grex", "igrex", "lex", "grms"); tab = {}
    for q in sorted(Path(d).iterdir()):
        if (q / "scores.json").exists():
            sc = json.loads((q / "scores.json").read_text())
            tab[q.name] = {k: sc[k] for k in keys + tuple(k + ".mcc" for k in keys) + ("ink_share", "shape")}
    (REPO / "results" / "segments.json").write_text(json.dumps(tab, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if "segments" in a:
        d = a[a.index("segments") + 1]; segment_scores(d); fig_segment_pages(d)
    if "other" in a:
        fig_other_pages(a[a.index("other") + 1])
    if "fusion" in a:
        fig_fusion(a[a.index("fusion") + 1], a[a.index("fusion") + 2])
    if not a or "tiles" in a:
        R = tiles(); fig_box(R); composite_choice(R); fig_tiles(R); fig_operators(R); fig_face(); fig_scoring(); fig_sweep(); tab_segments(); tab_resolution(); tab_reveal(R)
