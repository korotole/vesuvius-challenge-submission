# Label-free texture features for ink detection in flattened CT surface volumes of PHerc. Paris 4

Carbon ink on carbonised papyrus has almost no X-ray density contrast. This repository holds seven texture
features that locate the ink in flattened surface volumes of PHerc. Paris 4 (Scroll 1) without labels and
without training, the code that scores them, and a 3-D viewer of whole segments (direct 3D ink segmentation based on the texture descriptors).

Write-up: [`docs/gradient_ink_cue.pdf`](docs/gradient_ink_cue.pdf).
Features: [`research/directional_change/notes/features.py`](research/directional_change/notes/features.py).

Six features share one read, the *face-band exceedance*: apply a local operator to every layer, mark the pixels
where its output exceeds the layer's 97th percentile, and take the share of these events with a normal depth
weight (σ 20 µm) centred 8 µm past the written face of the papyrus, pooled over 0.3 mm in-plane.

| feature | key in code | operator |
|---|---|---|
| **SPEX**, speck–pocket exceedance | `spex` | closing − opening with a 16 µm disk (white + black top-hat) |
| SPEX⁺ / SPEX⁻ | `spex+` / `spex-` | white top-hat (bright specks) / black top-hat (dark pockets) |
| **GREX**, gradient exceedance | `grex` | gradient magnitude, σ = 4 µm |
| IGREX, isotropic gradient exceedance | `igrex` | minor eigenvalue of the structure tensor, window 32 µm |
| LEX, Laws exceedance | `lex` | the 26 three-dimensional Laws masks |
| GRMS, gradient root mean square | `grms` | gradient energy in a 160 µm window, mean of the three strongest layers; no face, no events |

Scope: all scores are for PHerc. Paris 4. Appendix B of the write-up shows unscored maps of five published
segments of another scroll, PHerc. 0009B, with hand-drawn boxes around shapes that could be parts of letters; whether
they are is for others to judge. The direction and size of the effect have to be checked on every other
scroll before use. The settings were chosen on the scored tiles; chosen without the scored segment they give the
same scores.

## Results

80 human-labelled tiles of 8 segments at 7.91 µm against the human ink labels, and 9 whole segments against the
community ink prediction (mean AUC; MCC at the Otsu threshold of the map, which needs no labels):

| | tiles: AUC | 95 % interval | tiles: MCC | whole segments: AUC | whole segments: MCC |
|---|---|---|---|---|---|
| **SPEX** | **0.793** | 0.75–0.83 | 0.42 | 0.686 | 0.21 |
| SPEX⁺ | 0.786 | 0.74–0.82 | 0.41 | 0.679 | 0.20 |
| SPEX⁻ | 0.731 | 0.69–0.77 | 0.31 | 0.640 | 0.15 |
| **GREX** | 0.761 | 0.71–0.81 | 0.37 | 0.652 | 0.17 |
| IGREX | 0.745 | 0.70–0.79 | 0.33 | 0.658 | 0.18 |
| LEX | 0.776 | 0.73–0.82 | 0.40 | 0.668 | 0.18 |
| GRMS | 0.676 | 0.65–0.71 | 0.23 | 0.604 | 0.11 |

The highest quarter of a SPEX map holds 55 % of the ink at a precision of 59 % (ink share 27 %). The maps locate
inked areas at a few hundred micrometres and show parts and silhouettes of letters; they do not make text legible.

![tiles](docs/img/tiles.png)

*Per labelled segment the tile with the most ink: ink label, mean and maximum of the CT intensity over depth, the
seven maps (number: tile AUC) and a colour composite (red SPEX, green IGREX, blue LEX).*

![segment](research/directional_change/notes/fig/seg_20230702185753.jpg)

*Whole segment 20230702185753: community prediction, colour composite (red SPEX, green LEX, blue GRMS), mean and
maximum over depth, and the maps of SPEX, GREX, LEX and GRMS.*

## Setup

```
uv sync            # Python >= 3.11; or: python -m venv .venv && . .venv/bin/activate && pip install -e .
```

All commands below are run from the repository root with `uv run python <script>` (or `python <script>` in the
activated environment). `DC_WORKERS=<n>` sets the number of processes (default 4).

## Data

Everything comes from the Vesuvius Challenge open data, bucket `s3://vesuvius-challenge-open-data` (anonymous
access; <https://scrollprize.org/data>).

```
uv run python scripts/fetch_tiles.py            # the labelled tiles at 7.91 um (80 of PHerc. Paris 4, 3 of PHerc. 0009B): 0.7 GB on disk, 7 GB read
uv run python scripts/fetch_tiles.py --hires    # also the 80 tiles at 4.8 um and 2.4 um: 31 GB, resolution table only
uv run python scripts/prep_segment.py all       # the nine whole segments at 7.91 um: 2 - 6 GB each
uv run python scripts/prep_other.py all         # the five segments of PHerc. 0009B of Appendix B: about 1 - 2 GB each
```

The tiles are listed in [`data/tiles.json`](data/tiles.json), the segments in [`data/segments.json`](data/segments.json),
the PHerc. 0009B segments of Appendix B in [`data/other.json`](data/other.json).
`prep_segment.py s1_20230702185753` prepares one segment. Fetched tiles agree with the ones used for the article to
within one grey level in a few voxels (rounding of the image library); the binary labels are identical.

## Reproduce the write-up

The 7.91 µm tiles run in minutes on a laptop. The 2.4 µm tiles and the whole segments need a machine with
32–64 GB of memory. The values behind the write-up are already in [`results/`](results), so the figures can be
redrawn without recomputing. Scripts are in `research/directional_change/notes/`, written here as `notes/`.

| section of the write-up | command | output |
|---|---|---|
| 3 Method: Figs. 1–3 | `notes/tiles.py base`, then `notes/figures.py tiles` | `notes/fig/fig_face.pdf`, `fig_operators.pdf`, `fig_scoring.pdf` |
| 3.5 Settings: choice without the scored segment | `notes/tiles.py pct` | `results/percentile.json` (`loso_auc`) |
| 4.1 Tiles: Table 1, AUC, interior, MCC | `notes/tiles.py base` | `results/tiles.json`, tile maps under `out/` |
| 4.1 Table 1 interval, segment pairs, shifted labels, stroke interiors | `notes/checks.py maps` | `results/checks_maps.json` |
| 4.1 Table 2, Figs. 4–6 | `notes/figures.py tiles` | `notes/fig/tiletable.tex`, `fig_box.pdf`, `fig_corr.pdf`, `fig_tiles.pdf` |
| 4.2 Whole segments: Table 3, Appendix A | `notes/segments.py data/segments/s1_*`, then `notes/figures.py segments out/segments_spex tiles` | `results/segments.json`, `notes/fig/segtable.tex`, `seg_<id>.jpg` |
| 4.3 Statistic, depth, usual energy read, texture, GRMS at the face | `notes/ablation.py` | `results/ablation.json` |
| 4.3 Depth, width, pooling box: Fig. 7 | `notes/tiles.py sweep`, then `notes/figures.py tiles` | `results/sweep.json`, `notes/fig/fig_sweep.pdf` |
| 4.3 Size and percentile | `notes/tiles.py pct` | `results/percentile.json` |
| 4.3 One depth per tile | `notes/depth_prior.py` | `results/depth_prior.json` |
| 4.3 Surface estimate | `notes/checks.py surface` | `results/checks_surface.json` |
| 4.3 Isotropy, local contrast | `notes/isotropy.py` | `results/isotropy.json` |
| 4.3 Wider pooling | `notes/pooling.py` | `results/pooling.json` |
| 4.3 Resolution: Table 4 | `scripts/fetch_tiles.py --hires`, then `notes/tiles.py base` | `results/tiles.json` (grids `L1`, `L0`) |
| 4.3 Strongest layers of GRMS | `notes/grms_layers.py` | `results/grms_layers.json` |
| 4.4 What each feature reveals: Table 5 | `notes/figures.py tiles` | `notes/fig/revealtable.tex` |
| 5 Discussion: other scrolls (three labelled tiles of PHerc. 0009B) | `notes/other_scroll.py` | `results/other_scroll.json` |
| 5 Discussion: other descriptors | `DESCRIPTOR_CODE=<folder> notes/other_descriptors.py` | `results/other_descriptors.json` |
| Appendix B: segments of PHerc. 0009B | `scripts/prep_other.py all`, `notes/segments.py data/other/* --out out/segments_other`, then `notes/figures.py other out/segments_other` (boxes: `scripts/mark_regions.py out/segments_other`) | `notes/fig/other_<name>.jpg`, `otherappendix.tex` |
| Appendix B: fusion map of the last segment (Fig. 22) | `full_segment_all10.py` of the code at <https://doi.org/10.5281/zenodo.24392114> on the prepared segment (settings shallow, middle, deep; its minimum of 40 layers for depth bands lowered to 30), then `notes/figures.py fusion <its output> <folder with pred.png>` | `notes/fig/fig_fusion.pdf` |
| the write-up | `cd research/directional_change/notes && tectonic -X compile article.tex` | `article.pdf` |

`other_descriptors.py` is the only script that needs code from outside this repository (the descriptor volumes of
our earlier texture study); it backs one paragraph of the Discussion and no table or figure.

To use the features on your own data: `features.features(volume, px, dz)` returns the seven maps of a volume
`(layers, y, x)` with in-plane pitch `px` and layer pitch `dz` in µm.

## 3-D viewer

Every voxel of a whole segment, for the CT intensity and for each operator, with the face band and the events as
filters; boxes of 1 × 1 to 3 × 3 regions (512 px each); several segments. It uses the settings of `features.py`.

```
uv run python scripts/prep_segment.py s1_20230702185753           # a Scroll 1 segment (2 - 6 GB)
uv run python scripts/prep_other.py PHerc0009B_20250919131642 --out data/segments   # the PHerc. 0009B segment of Appendix B (1 GB)
uv run python viewer3d/serve.py                                   # every prepared segment
```

then open <http://localhost:8765/viewer.html>. It runs on one computer; no remote machine is involved. Voxel volumes
are computed by the server on request (the index at start, about a minute per segment; a region in a few seconds).
Overview maps beyond the prediction appear once `segments.py` has computed the maps of a segment. For the PHerc. 0009B
segment, `scripts/fusion_volume.py` adds the fusion of our earlier texture study as a further volume. Details: [`viewer3d/README.md`](viewer3d/README.md).

## Data and licence

* Surface volumes, ink labels and ink predictions of PHerc. Paris 4: Vesuvius Challenge open data, paths
  `PHercParis4/segments/<segment>/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr`,
  `.../ink-labels/2.4um-volume-20260411134726/20260918/` and `.../ink-detection/` (bucket listing:
  <https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/index.html>).
* Licence of the data: CC BY-NC 4.0 unless otherwise noted for specific assets. The EduceLab-Scrolls data are
  copyrighted by EduceLab / The University of Kentucky. Please cite the datasets: Parsons et al., *EduceLab-Scrolls:
  Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT*, arXiv:2304.02084, and Angelotti et al.,
  *Vesuvius Challenge - CT Scans of Herculaneum Papyri*, Vesuvius Challenge.
* Code, write-up and figures: CC BY-NC 4.0 ([`LICENSE`](LICENSE)).

## Authors

Oleksandr Korotetskyi (Czech Technical University in Prague, korotole@cvut.cz) and Michal Haindl (Institute of
Information Theory and Automation, Czech Academy of Sciences, haindl@utia.cas.cz).
