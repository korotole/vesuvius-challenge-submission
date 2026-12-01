# Segment 3-D viewer

A browser viewer of whole scroll segments at 7.91 µm: every voxel of a 512 × 512 px region (or of 2 × 2 or
3 × 3 regions) is drawn as a point, for the CT intensity and for the per-voxel amplitudes behind the maps of
the article (SPEX, SPEX⁺, SPEX⁻, GREX, IGREX, LEX, GRMS). A threshold, a layer range, the band around the
written face and the per-layer events can be switched on the GPU; an overview map picks the region.

No build step and no dependencies besides the Python environment of the repository; three.js comes from a CDN.

## Run

```
python scripts/prep_segment.py <name> <sample> <segment> <surface volume .zarr> <prediction .tif>   # once per segment
python viewer3d/serve.py [segment ...] [--precompute] [--segments data/segments] [--maps out/segments_spex] [--port 8765] [--workers 6]
```

then open <http://localhost:8765/viewer.html> (`?seg=<name>` picks the segment, `?box=2` or `3` the box size).

- `prep_segment.py` writes `data/segments/<name>/{vol.npy, mask.png, pred.png, meta.json}`; a folder with
  these files is a *prepared* segment.
- Without names `serve.py` shows every prepared segment.
- Everything runs on one computer: the server listens on `127.0.0.1` only and reads the prepared segments from
  disk. Internet is needed once per segment for `prep_segment.py`, and for three.js, which the page loads from a CDN.
- A segment is usable right after `prep_segment.py`: the voxel volumes are computed on request. Overview maps other
  than the prediction appear once `research/directional_change/notes/segments.py` has written the maps of the segment.
- `FUSION_CODE=<scripts folder of https://doi.org/10.5281/zenodo.24392114> python scripts/fusion_volume.py
  data/segments/<name>` writes `fusion.npy` into the segment folder; the viewer then offers the volume "Fusion" for it
  (the index is rebuilt at the next start).
- Any further map of a segment, saved as `<maps>/<name>/extra.<title>.png` (title of letters, digits and `_`) at the size of the segment, is offered as
  an overview map. The PHerc. 0009B segment 20250919131642 (`scripts/prep_other.py PHerc0009B_20250919131642 --out
  data/segments`) is shown this way with the fusion maps of Appendix B of the write-up.
- What is missing is computed and kept on disk: `index.json` at start (about a minute per segment), a region
  on its first request (a few seconds, all volumes at once), or all regions in the background with
  `--precompute`. Overview maps are reduced from the whole-segment maps in `--maps` (made by
  `research/directional_change/notes/segments.py`) and from `pred.png`.
- A request that cannot be answered gets 404 with the reason as text; a computation that fails gets 500 with
  the error, which is also printed by the server.
- `research/directional_change/notes/viewer_data.py <segment dir> --out viewer3d [--index-only]` does the
  same computation without the server.

## Data format

Everything of a segment lies in `viewer3d/<name>/` and is served as static files.

| file | content |
|---|---|
| `index.json` | see below |
| `r3_<row>_<col>/<volume>.u8.gz` | gzip of uint8, C order (layer, y, x), D × 512 × 512; one file per volume key |
| `r3_<row>_<col>/down.u8.gz` | 512 × 512: depth of the written face, layer index × 4 |
| `r3_<row>_<col>/pred.u8.gz` | 512 × 512: community prediction; written last, so it marks a complete region |
| `overview_<map>.png` | whole-segment map reduced by `overview_scale` |

Region (row, col) covers the pixels `row·R … row·R+R`, `col·R … col·R+R`; regions at the edge are zero-padded.

`index.json`: `name`; `dims` {D, H, W}; `R` (512); `px_um`; `regions` [[row, col], …] inside the mask;
`limits` {volume: [low, high]}, the values mapped to 0 and 255, the same for all regions; `q95` {volume:
[per layer]}, the percentile `percentile` of each layer on the 0–255 scale (voxels above it are events);
`prefix` of the region folders (`r2_`; it changes when the computation does, and the server then rebuilds
the index); `band` {shift, half} of the face band in layers; `volumes` [{key, title}]; `overviews` [map];
`overview_scale`.

## Architecture

```
viewer_data.py   computation: VOLUMES table, Block (a region with margin), Segment (prepared folder),
                    build_index, write_region(s)            (research/directional_change/notes/)
serve.py            SegmentStore: what is shown, makes index / region / overview when missing, locks
                    Handler: routes /segments.json and static files, turns failures into 404 / 500
viewer.html, .css   markup and style
js/config.js        display names, the toggles, constants
js/data.js          SegmentData: index.json, gzip'd regions, assembly of a box of regions
js/voxelsort.js     counting sort of the voxels by value (the threshold is then a draw range)
js/scene.js         VoxelScene: three.js scene, shader and uniforms, face, prediction, box and ticks, cloud cache
js/overview.js      OverviewMap: map, region grid, click, box size
js/panel.js         ControlPanel: lists, sliders, toggles, texts
js/ui.js            LoadingIndicator, error box
js/main.js          Viewer: holds region and box size, connects the parts
```

## Extending

**A volume**: one entry in `VOLUMES` of `viewer_data.py` (key, title, function of a `Block`, scaling rule).
Delete `viewer3d/<name>/index.json` of the segments that should show it (the server rebuilds it at start);
regions on disk get the new file on their next request. The viewer lists it by its title; a shorter name is
optional in `VOLUME_NAMES` of `js/config.js`. If the change alters existing volumes, change `PREFIX` instead,
so that old regions are not mixed with new ones.

**A toggle**: one entry in `TOGGLES` of `js/config.js` (id, label, tooltip, `apply(scene, on)`). For a new
voxel filter also add a 0/1 uniform in `js/scene.js` (to `uniforms` and to the vertex shader) and its name to `FILTERS` there;
for a new drawn layer add it to `layers` of `VoxelScene`.

**An overview map**: its key in `OVERVIEWS` of `viewer_data.py` (the file `<maps>/<name>/<key>.png` must
exist) and its name in `OVERVIEW_NAMES` of `js/config.js`; needs a new `index.json` as above.

**Another data source**: a class with the interface of `SegmentData` (`index`, `D/H/W/R`, `has`, `touches`,
`box`, `overviewUrl`) used in `js/main.js`.
