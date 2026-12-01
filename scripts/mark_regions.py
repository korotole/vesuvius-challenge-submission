#!/usr/bin/env python3
"""Mark regions by hand on the pieces of data/other.json: a page in the browser shows one piece at a time (colour
composite or a single map) with the published prediction beside it for orientation (the mean over depth where a
piece has no prediction), boxes are drawn with the mouse on the left image and saved at once to data/other_boxes.json as
{name: [[x0, y0, x1, y1], ...]} in fractions of the image width and height.  research/directional_change/notes/
figures.py draws these boxes, numbered, on the pages of Appendix B.

  python scripts/mark_regions.py <folder with <name>/<map>.png of segments.py> [--port 8770]
  then open http://localhost:8770

Drag: new box (its size in mm is shown while dragging).  Click on a box: delete it.  Left / right arrow: previous /
next piece.  Keys 1-8: map.  Each image carries a scale bar; the bar above the images lists the size of every box.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BOXES = ROOT / "data" / "other_boxes.json"
MAPS = {"composite": "composite: red SPEX, green LEX, blue GRMS", "spex": "SPEX", "grex": "GREX", "lex": "LEX", "grms": "GRMS",
        "pred": "published prediction", "meanz": "mean over depth", "maxz": "max over depth"}
SIDE = 1800                       # longest side of the served image, px

PAGE = """<!doctype html><meta charset="utf-8"><title>Mark regions</title>
<style>
 body { margin: 0; font: 14px system-ui, sans-serif; background: #111; color: #ddd; }
 #bar { padding: 8px 12px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; position: sticky; top: 0; background: #111; }
 button, select { font: inherit; padding: 4px 10px; }
 .pane { position: relative; display: inline-block; margin: 0 0 12px 12px; vertical-align: top; user-select: none; }
 #wrap { cursor: crosshair; }
 .pane img { display: block; max-width: calc(50vw - 20px); max-height: calc(100vh - 90px); }
 .pane i { display: block; font-style: normal; color: #999; padding-bottom: 2px; }
 #ref .box { pointer-events: none; }
 .bar { position: absolute; left: 8px; height: 6px; background: #fff; border: 1px solid #000; pointer-events: none; }
 .let { position: absolute; border: 1px dashed #ffd400; pointer-events: none; }
 .let span { position: absolute; left: 0; top: -19px; color: #ffd400; text-shadow: 0 0 3px #000, 0 0 3px #000; white-space: nowrap; }
 .bar span { position: absolute; left: 0; top: -19px; color: #fff; text-shadow: 0 0 3px #000, 0 0 3px #000; white-space: nowrap; }
 .box { position: absolute; border: 2px solid #00e5ff; box-sizing: border-box; }
 .box span { position: absolute; left: 0; top: -18px; color: #00e5ff; font-weight: 600; }
 .box:hover { border-color: #ff5252; background: rgba(255, 82, 82, .15); }
 #new { position: absolute; border: 2px dashed #fff; box-sizing: border-box; display: none; pointer-events: none; }
</style>
<div id="bar"><button id="prev">&larr; previous</button><b id="name"></b><button id="next">next &rarr;</button>
 <select id="map"></select><span id="count"></span><span>drag: new box &middot; click a box: delete &middot; saved automatically</span></div>
<div class="pane" id="wrap"><i id="lt"></i><img id="img" draggable="false"><div id="new"></div><div class="bar" id="bar1"><span></span></div><div class="let" id="let"><span>3 x 4 mm, about one letter</span></div></div><div class="pane" id="ref"><i id="rt"></i><img id="rimg" draggable="false"><div class="bar" id="bar2"><span></span></div></div>
<script>
const $ = id => document.getElementById(id);
let names = [], maps = {}, boxes = {}, refs = {}, sizes = {}, i = 0, start = null;
const mm = b => { const [h, w] = sizes[names[i]]; return `${((b[2] - b[0]) * w).toFixed(1)} x ${((b[3] - b[1]) * h).toFixed(1)} mm`; };
const rel = e => { const r = $('img').getBoundingClientRect(); return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]; };
function draw() {
  document.querySelectorAll('.box').forEach(b => b.remove());
  (boxes[names[i]] || []).forEach((b, k) => {
    const d = document.createElement('div'); d.className = 'box'; d.innerHTML = '<span>' + (k + 1) + '</span>'; d.title = mm(b);
    const place = (el, im) => { const t = im.offsetTop, h = im.offsetHeight, w = im.offsetWidth;
      el.style.cssText = `left:${b[0] * w}px;top:${t + b[1] * h}px;width:${(b[2] - b[0]) * w}px;height:${(b[3] - b[1]) * h}px`; };
    place(d, $('img'));
    d.addEventListener('mousedown', e => e.stopPropagation());
    d.addEventListener('click', () => { boxes[names[i]].splice(k, 1); save(); draw(); });
    $('wrap').appendChild(d);
    const c = d.cloneNode(true); place(c, $('rimg')); $('ref').appendChild(c);
  });
  const [h, w] = sizes[names[i]], len = w > 30 ? 10 : 5;                      // scale bar of 5 or 10 mm
  [['bar1', 'img'], ['bar2', 'rimg']].forEach(([b, im]) => {
    $(b).style.width = len / w * $(im).offsetWidth + 'px'; $(b).style.top = $(im).offsetTop + $(im).offsetHeight - 14 + 'px'; $(b).firstChild.textContent = len + ' mm';
  });
  const im = $('img'), l = $('let');                                          // a letter of the hands read so far, for comparison
  l.style.width = 3 / w * im.offsetWidth + 'px'; l.style.height = 4 / h * im.offsetHeight + 'px';
  l.style.left = 8 + len / w * im.offsetWidth + 30 + 'px'; l.style.top = im.offsetTop + im.offsetHeight - 10 - 4 / h * im.offsetHeight + 'px';
  $('count').textContent = `${w.toFixed(1)} x ${h.toFixed(1)} mm  -  ` + (boxes[names[i]] || []).map((b, k) => `${k + 1}: ${mm(b)}`).join('   ');
}
function show() {
  $('name').textContent = `${names[i]}  (${i + 1} / ${names.length})`; const r = refs[names[i]];
  $('lt').textContent = maps[$('map').value] + '  (draw here)'; $('rt').textContent = maps[r] + (r === 'pred' ? '' : '  (no published prediction)');
  $('img').src = `img/${names[i]}/${$('map').value}`; $('rimg').src = `img/${names[i]}/${r}`; draw();
}
function save() { fetch('boxes', { method: 'POST', body: JSON.stringify(boxes) }); }
function step(d) { i = (i + d + names.length) % names.length; show(); }
$('prev').onclick = () => step(-1); $('next').onclick = () => step(1); $('map').onchange = show;
$('wrap').addEventListener('mousedown', e => { start = rel(e); $('new').style.display = 'block'; });
window.addEventListener('mousemove', e => {
  if (!start) return; const p = rel(e);
  const im = $('img'), w = im.offsetWidth, h = im.offsetHeight;
  $('count').textContent = 'new box: ' + mm([Math.min(start[0], p[0]), Math.min(start[1], p[1]), Math.max(start[0], p[0]), Math.max(start[1], p[1])]);
  $('new').style.cssText = `display:block;left:${Math.min(start[0], p[0]) * w}px;top:${im.offsetTop + Math.min(start[1], p[1]) * h}px;width:${Math.abs(p[0] - start[0]) * w}px;height:${Math.abs(p[1] - start[1]) * h}px`;
});
window.addEventListener('mouseup', e => {
  if (!start) return; const p = rel(e), b = [Math.min(start[0], p[0]), Math.min(start[1], p[1]), Math.max(start[0], p[0]), Math.max(start[1], p[1])];
  start = null; $('new').style.display = 'none';
  if (b[2] - b[0] > 0.005 && b[3] - b[1] > 0.005) { (boxes[names[i]] = boxes[names[i]] || []).push(b.map(v => +v.toFixed(4))); save(); draw(); }
});
window.addEventListener('keydown', e => {
  if (e.key === 'ArrowLeft') step(-1); else if (e.key === 'ArrowRight') step(1);
  else if (/^[1-9]$/.test(e.key) && +e.key <= $('map').options.length) { $('map').selectedIndex = +e.key - 1; show(); }
});
fetch('state').then(r => r.json()).then(s => {
  names = s.names; boxes = s.boxes; maps = s.maps; refs = s.refs; sizes = s.sizes; $('img').onload = $('rimg').onload = draw; window.onresize = draw; Object.entries(s.maps).forEach(([k, t], n) => $('map').add(new Option(`${n + 1}  ${t}`, k))); show();
});
</script>"""


class Handler(BaseHTTPRequestHandler):
    folder = None

    def send(self, body, kind):
        self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def image(self, name, key):
        """One map of a piece as JPEG, reduced to SIDE px."""
        read = lambda k: cv2.imread(str(self.folder / name / f"{k}.png"), 0)
        im = np.dstack([read(k) for k in ("grms", "lex", "spex")]) if key == "composite" else read(key)      # BGR
        s = SIDE / max(im.shape[:2])
        return cv2.imencode(".jpg", cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()

    def do_GET(self):
        path = unquote(self.path).strip("/")
        pieces = [e for e in json.loads((ROOT / "data" / "other.json").read_text()) if (self.folder / e["name"] / "spex.png").exists()]
        names = [e["name"] for e in pieces]
        if path == "":
            self.send(PAGE.encode(), "text/html; charset=utf-8")
        elif path == "state":
            self.send(json.dumps({"names": names, "maps": MAPS, "sizes": {n: json.loads((self.folder / n / "meta.json").read_text())["size_mm"] for n in names}, "refs": {e["name"]: "pred" if e.get("prediction") else "meanz" for e in pieces}, "boxes": json.loads(BOXES.read_text()) if BOXES.exists() else {}}).encode(), "application/json")
        elif path.startswith("img/") and path.split("/")[1] in names and path.split("/")[2] in MAPS:
            self.send(self.image(*path.split("/")[1:3]), "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self):
        boxes = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        BOXES.write_text(json.dumps({k: v for k, v in boxes.items() if v}, indent=1)); self.send(b"{}", "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path); ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    Handler.folder = a.folder.resolve()
    print(f"open http://localhost:{a.port}   (boxes are saved to {BOXES})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
