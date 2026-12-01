// Overview of the whole segment at the bottom left: a map of choice, the grid of regions and the shown box.
// Click a region to load it; the list next to the maps sets the size of the box.
import { $ } from './ui.js';
import { OVERVIEW_NAMES, OVERVIEW_MAX_WIDTH } from './config.js';

export class OverviewMap {
  // onPick([row, col]) on a click, onBox(B) when the box size is changed
  constructor(segment, { onPick, onBox }) {
    const { H, W, R, index } = segment, S = index.overview_scale;
    this.segment = segment; this.canvas = $('ovc'); this.image = new Image();
    this.region = null; this.B = 1;
    const k = Math.min(1, OVERVIEW_MAX_WIDTH / (W / S), Math.max(120, innerHeight - $('panel').offsetHeight - 110) / (H / S));   // below the control panel
    this.canvas.width = Math.round(W / S * k); this.canvas.height = Math.round(H / S * k);
    this.cell = R / S * k;                       // side of a region on the canvas
    this.image.onload = () => this.draw();
    index.overviews.forEach(m => $('ov').add(new Option('Map: ' + (OVERVIEW_NAMES[m] || m), m)));
    $('ov').addEventListener('change', e => { this.image.src = segment.overviewUrl(e.target.value); });
    if (index.overviews.length) this.image.src = segment.overviewUrl(index.overviews[0]);
    this.canvas.addEventListener('click', e => onPick([Math.floor(e.offsetY / this.cell), Math.floor(e.offsetX / this.cell)]));
    $('bx').addEventListener('change', e => onBox(+e.target.value));
  }

  // The box is drawn as B x B regions from the next draw on.
  setBox(B) { this.B = B; $('bx').value = String(B); }

  // Mark the shown region and say where it is.
  setRegion(region) {
    const { R, index } = this.segment, L = this.B * R, x0 = region[1] * R, y0 = region[0] * R;
    this.region = region; this.draw();
    $('reg').textContent = `x ${x0}–${x0 + L} · y ${y0}–${y0 + L} px · ${(L * index.px_um / 1000).toFixed(1)} mm`;
  }

  draw() {
    const c = this.canvas, g = c.getContext('2d'), q = this.cell, r = this.region;
    g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height);
    if (this.image.complete && this.image.naturalWidth) g.drawImage(this.image, 0, 0, c.width, c.height);
    g.strokeStyle = '#ffffff22'; g.lineWidth = 1;
    for (const x of this.segment.index.regions) g.strokeRect(x[1] * q, x[0] * q, q, q);
    if (r) { g.strokeStyle = '#ff3b30'; g.lineWidth = 2; g.strokeRect(r[1] * q, r[0] * q, q * this.B, q * this.B); }
  }
}
