// Entry of viewer.html (?seg=<segment>&box=<1|2|3>): builds the parts and holds what they share,
// the shown region and the size of the box.
import { $, reportErrors, LoadingIndicator } from './ui.js';
import { FALLBACK_SEGMENT, START_SHARE, cacheSize } from './config.js';
import { startThreshold } from './voxelsort.js';
import { SegmentData } from './data.js';
import { VoxelScene } from './scene.js';
import { OverviewMap } from './overview.js';
import { ControlPanel } from './panel.js';

const ARROWS = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };

class Viewer {
  constructor(segment, panel, busy) {
    this.segment = segment; this.panel = panel; this.busy = busy;
    this.B = 1;                    // B x B regions are shown together
    this.region = null;            // [row, col] of the first of them
    this.token = 0;                // the latest call of show() wins
    this.depthScale = panel.defaultDepthScale;
    this.scene = new VoxelScene({ D: segment.D, R: segment.R, band: segment.index.band });
    this.overview = new OverviewMap(segment, { onPick: r => this.setRegion(r), onBox: B => this.setBox(B) });
    panel.connect(segment, this.scene, {
      onVolume: () => this.show(), onThreshold: T => this.setThreshold(T), onDepthScale: f => this.setDepthScale(f) });
    addEventListener('keydown', e => {
      const d = ARROWS[e.key], B = this.B, r = this.region;
      if (d && r && e.target.tagName !== 'INPUT' && e.target.tagName !== 'SELECT') { e.preventDefault(); this.setRegion([r[0] + d[0] * B, r[1] + d[1] * B]); }
    });
    addEventListener('resize', () => this.layout()); this.layout();
    this.scene.start();
  }

  // The left side holds the settings and the overview: centre the rendering in the free area to their right.
  layout() {
    const left = Math.min(innerWidth * 0.5, Math.max($('panel').getBoundingClientRect().right, $('map').getBoundingClientRect().right) + 8);
    this.scene.layout(left); this.busy.centreAt(left + (innerWidth - left) / 2);
  }

  // 1 x 1, 2 x 2 or 3 x 3 regions.
  setBox(B) {
    this.B = B; this.overview.setBox(B);
    this.scene.clearClouds(); this.scene.setBoxSide(B * this.segment.R);
    if (this.region) this.setRegion(this.region);
  }

  // Move the box to region r (its first row and column); regions are computed by the server on first request.
  async setRegion(r) {
    const { segment, scene, B } = this;
    if (!segment.touches(r, B)) return;
    let down, pred;
    try { [down, pred] = await Promise.all([segment.box(r, 'down', 1, B), segment.box(r, 'pred', 1, B)]); }
    catch (e) { this.panel.note(`Region ${r[0]}, ${r[1]} could not be loaded`); return; }
    if (B !== this.B) return;      // the box size was changed meanwhile, and with it this region is loaded again
    this.region = r; this.overview.setRegion(r);
    scene.setSurface(r, down, pred);
    this.setDepthScale(this.depthScale); await this.show();
  }

  // Show the chosen volume in the current box, with the threshold at the strongest 2 %.
  async show() {
    if (!this.region) return;
    const { segment, scene, panel, B } = this, my = ++this.token, key = panel.volume, id = B + ':' + this.region.join('_') + '/' + key;
    panel.note('Loading… new regions take a few seconds each');
    let cloud = scene.clouds.get(id);
    if (!cloud) {
      const raw = await segment.box(this.region, key, segment.D, B);
      cloud = await this.busy.track('Building 3-D points',
        new Promise(ok => requestAnimationFrame(() => setTimeout(() => ok(scene.buildCloud(raw, B * segment.R)), 30))));   // let the indicator paint first
      if (my !== this.token) { cloud.geometry.dispose(); return; }
      scene.keepCloud(id, cloud, cacheSize(B));
    }
    scene.showCloud(cloud);
    this.setThreshold(startThreshold(cloud.ge, cloud.N, START_SHARE));
    scene.setEventLevels((segment.index.q95 || {})[key] || []);
    panel.note('Arrow keys move the box · click the overview to jump');
  }

  setThreshold(T) { if (this.scene.cloud) this.panel.showThreshold(T, this.scene.setThreshold(T), this.scene.cloud.N); }

  setDepthScale(f) { this.depthScale = f; this.scene.setDepthScale(f); this.panel.showDepthScale(f); }
}

reportErrors($('err'));
const busy = new LoadingIndicator($('busy'), $('busyTxt'), $('busyBar'));
const panel = new ControlPanel();
const query = new URLSearchParams(location.search);
const names = await SegmentData.list(busy.track).catch(() => []);
const name = query.get('seg') || names[0] || FALLBACK_SEGMENT;
panel.showSegments(names, name, query);
panel.note('Preparing the segment index (about a minute the first time)…');
const segment = await SegmentData.open(name, busy.track);
const viewer = new Viewer(segment, panel, busy);
const box = query.get('box');
if ([...$('bx').options].some(o => o.value === box)) viewer.setBox(+box);
viewer.setRegion(segment.index.regions[segment.index.regions.length >> 1]);   // start in the middle of the segment
