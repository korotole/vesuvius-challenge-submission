// The data of one segment as the server offers them: index.json and the gzip'd uint8 arrays of its regions.
import { LEGACY_PREFIX } from './config.js';

const json = url => fetch(url).then(r => r.json());
const untracked = (label, promise) => promise;

// Copy one region (depth x R x R) into its cell (dy, dx) of a box of side L.
export function placeRegion(out, a, depth, R, L, dy, dx) {
  for (let z = 0; z < depth; z++) for (let y = 0; y < R; y++)
    out.set(a.subarray((z * R + y) * R, (z * R + y + 1) * R), (z * L + dy * R + y) * L + dx * R);
}

export class SegmentData {
  // `track(label, promise)` reports what is being loaded (LoadingIndicator.track); `base` is the server's address.
  static list(track = untracked, base = '') { return track('Connecting', json(base + 'segments.json')); }

  static async open(name, track = untracked, base = '') {
    return new SegmentData(name, await track('Preparing segment index', json(`${base}${name}/index.json`)), track, base);
  }

  constructor(name, index, track = untracked, base = '') {
    this.name = name; this.index = index; this.track = track; this.url = base + name;
    this.D = index.dims.D; this.H = index.dims.H; this.W = index.dims.W; this.R = index.R;
    this.regions = new Set(index.regions.map(r => r[0] + '_' + r[1]));
  }

  has(row, col) { return this.regions.has(row + '_' + col); }

  // Does the box of B x B regions with the corner `reg` touch the segment?
  touches(reg, B) {
    for (let dy = 0; dy < B; dy++) for (let dx = 0; dx < B; dx++) if (this.has(reg[0] + dy, reg[1] + dx)) return true;
    return false;
  }

  overviewUrl(map) { return `${this.url}/overview_${map}.png`; }

  // One array of a region: a volume key of index.json (D x R x R), or 'down' / 'pred' (R x R).
  region(reg, name) {
    return this.track('Loading regions', (async () => {
      const r = await fetch(`${this.url}/${this.index.prefix || LEGACY_PREFIX}${reg[0]}_${reg[1]}/${name}.u8.gz`);
      if (!r.ok) throw new Error(`missing ${name} for region ${reg}`);
      return new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
    })());
  }

  // The B x B regions from `reg` on merged into one array (depth x L x L); regions outside the segment stay 0.
  async box(reg, name, depth, B) {
    if (B === 1) return this.region(reg, name);
    const R = this.R, L = B * R, out = new Uint8Array(depth * L * L), jobs = [];
    for (let dy = 0; dy < B; dy++) for (let dx = 0; dx < B; dx++) if (this.has(reg[0] + dy, reg[1] + dx))
      jobs.push(this.region([reg[0] + dy, reg[1] + dx], name).then(a => placeRegion(out, a, depth, R, L, dy, dx)));
    await Promise.all(jobs); return out;
  }
}
