// Everything declared once: names shown for the data of index.json, the toggles, and the constants of the viewer.

// Names in the volume list; a volume without an entry is shown with its title from index.json.
export const VOLUME_NAMES = {
  raw: 'CT intensity', spex: 'SPEX · closing − opening', spex_plus: 'SPEX⁺ · bright specks', spex_minus: 'SPEX⁻ · dark pockets',
  grex: 'GREX · gradient magnitude', igrex: 'IGREX · isotropic gradient', grms: 'GRMS · gradient energy', lex: 'LEX · Laws masks', fusion: 'Fusion · Laws energy, wavelet, long-run emphasis',
};
export const DEFAULT_VOLUMES = ['spex', 'spex_plus'];        // the first one the segment has is shown at start

// Names in the list of overview maps; a map without an entry is shown with its key.
export const OVERVIEW_NAMES = {
  pred: 'Prediction', meanz: 'Mean over depth', maxz: 'Max over depth', 'spex': 'SPEX', 'spex+': 'SPEX⁺', 'spex-': 'SPEX⁻',
  'grex': 'GREX', 'igrex': 'IGREX', 'lex': 'LEX', grms: 'GRMS',
};

// The check boxes of the panel, in order.  apply(scene, on) is called at start and on every change;
// scene.setFilter switches a filter of the voxel shader, scene.setLayerVisible a layer drawn besides the voxels.
export const TOGGLES = [
  { id: 'band', label: 'Face band only', title: 'Only voxels within 25 µm of the centre of the depth weight (8 µm past the written face)',
    apply: (scene, on) => scene.setFilter('band', on) },
  { id: 'exc', label: 'Events only', title: 'Only voxels above the 97th percentile of their layer: the events that SPEX, GREX and LEX count',
    apply: (scene, on) => scene.setFilter('events', on) },
  { id: 'face', label: 'Show face', title: 'Depth of the written face per column, white',
    apply: (scene, on) => scene.setLayerVisible('face', on) },
  { id: 'pred', label: 'Show prediction', title: 'Community ink prediction, drawn below the box in orange', checked: true,
    apply: (scene, on) => scene.setLayerVisible('pred', on) },
];

export const FALLBACK_SEGMENT = 's1_2p4_20230702185753';   // when neither ?seg= nor the server names one
export const LEGACY_PREFIX = 'r_';                         // region folders of an index.json without "prefix"
export const START_SHARE = 0.02;                           // the threshold starts at the strongest 2 % of the voxels
export const cacheSize = B => B === 1 ? 3 : 1;             // voxel clouds kept for a box of B x B regions
export const MAX_LAYERS = 128;                             // length of the per-layer array of the shader (uQ)
export const OVERVIEW_MAX_WIDTH = 330;                     // px
export const BACKGROUND = 0x101014, BOX_COLOUR = 0x777777, FACE_COLOUR = 0xffffff, PRED_COLOUR = 0xff8a1f;
export const PRED_LEVEL = 127;                             // prediction above it is drawn
export const PRED_Z = -3;                                  // layers; the prediction lies just below the box

// 's1_2p4_20230702185753' -> 'Scroll 1 · 20230702185753'
export const segmentLabel = name => name.replace(/^s(\d+)[a-z]*_(?:\dp\d_)?/, 'Scroll $1 · ');
