// Page-level helpers: element lookup, the error box and the loading indicator.

export const $ = id => document.getElementById(id);

// Show uncaught errors in the box at the top right.
export function reportErrors(box) {
  const fail = m => { box.style.display = 'block'; box.textContent = m; };
  addEventListener('error', e => fail('JS error: ' + (e.message || e)));
  addEventListener('unhandledrejection', e => fail('Error: ' + (e.reason && e.reason.message || e.reason)));
}

// What is in progress, how many parts are done, and the time since it started.
export class LoadingIndicator {
  constructor(root, text, bar) {
    this.root = root; this.text = text; this.bar = bar;
    this.pending = 0; this.done = 0; this.started = 0; this.label = '';
    this.track = this.track.bind(this);          // handed to the data source as a plain function
    setInterval(() => this.render(), 500);
  }

  // Count a pending part; the first one of a batch starts the clock.
  async track(label, promise) {
    if (!this.pending) { this.started = performance.now(); this.done = 0; }
    this.label = label; this.pending++; this.render();
    try { return await promise; } finally { this.pending--; this.done++; this.render(); }
  }

  render() {
    if (!this.pending) { this.root.style.display = 'none'; return; }
    const n = this.done + this.pending, sec = ((performance.now() - this.started) / 1000).toFixed(0);
    this.root.style.display = 'flex'; this.bar.style.width = (100 * this.done / n) + '%';
    this.text.textContent = n > 1 ? `${this.label} ${this.done} / ${n} · ${sec} s` : `${this.label} · ${sec} s`;
  }

  centreAt(x) { this.root.style.left = x + 'px'; }
}
