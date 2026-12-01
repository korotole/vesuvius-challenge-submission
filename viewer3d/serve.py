#!/usr/bin/env python3
"""Server of the 3-D viewer: static files of this folder, and regions computed on request.

  python viewer3d/serve.py [segment ...] [--precompute] [--segments data/segments] [--maps out/segments_spex] [--port 8765]
Segments are named by their folder in --segments (vol.npy, mask.png, pred.png; made by scripts/prep_segment.py);
without names every prepared segment is shown.  /segments.json lists them.
Whatever is missing is computed: <segment>/index.json at start (about a minute per segment),
<segment>/r2_<row>_<col>/<volume>.u8.gz on first request (a few seconds per region, all volumes at once), or
for all regions of the named segments in the background with --precompute; everything is kept on disk;
<segment>/overview_<map>.png is made from the whole-segment maps of segments.py when they exist.
"""
import argparse
import json
import re
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research" / "directional_change" / "notes"))
import viewer_data as BV       # noqa: E402

DEFAULT = ["all"]
SEG = r"(\w[\w.-]*)"              # a segment folder name


class NotAvailable(Exception):
    """The requested file is not something this server has or can make (answered with 404 and the message)."""


class SegmentStore:
    """The data of the viewer, under `root`: <segment>/index.json, regions and overviews, made when missing."""

    def __init__(self, root, segments_dir, maps_dir, names, workers):
        self.root, self.segments_dir, self.maps_dir, self.names, self.workers = root, segments_dir, maps_dir, names, workers
        self._locks, self._guard = {}, threading.Lock()
        self._segments = {}                                          # name -> BV.Segment (mask and prediction in memory)
        self._stopping = threading.Event()
        self._makers = ((re.compile(SEG + r"/index\.json"), self._make_index),
                        (re.compile(SEG + r"/overview_([\w.+-]+)\.png"), self._make_overview),
                        (re.compile(SEG + "/" + BV.PREFIX + r"(\d+)_(\d+)/(\w+)\.u8\.gz"), self._make_region))

    def prepared(self):
        return sorted(d.name for d in self.segments_dir.iterdir() if all((d / f).exists() for f in ("vol.npy", "meta.json", "pred.png")))

    def shown(self):
        """Names of the segments offered to the viewer."""
        prepared = self.prepared()
        return prepared if self.names == ["all"] else [n for n in self.names if n in prepared]

    def overviews(self, name):
        """Overview maps of a segment: the standard ones and any further <maps>/<name>/extra.<title>.png."""
        have = lambda k: (self.segments_dir / name / "pred.png" if k == "pred" else self.maps_dir / name / f"{k}.png").exists()
        return [k for k in BV.OVERVIEWS if have(k)] + sorted(q.stem for q in (self.maps_dir / name).glob("extra.*.png"))

    def build_indexes(self):
        """index.json of every shown segment that has none, or one made with other settings or other overview maps."""
        for name in self.shown():
            f = self.root / name / "index.json"; index = json.loads(f.read_text()) if f.exists() else {}
            if index.get("prefix") != BV.PREFIX or [v["key"] for v in index["volumes"]] != [v.key for v in BV.volumes(self.segments_dir / name)]:
                print("building index of", name, flush=True)
                BV.build_index(self.segments_dir / name, self.root / name, self.workers); index = json.loads(f.read_text())
            if index["overviews"] != self.overviews(name):
                index["overviews"] = self.overviews(name); f.write_text(json.dumps(index))

    def precompute(self):
        """All regions of the shown segments that are not on disk yet, segment by segment."""
        try:
            for name in self.shown():
                index = self._index(name); todo = BV.missing_regions(index, self.root / name)
                print(f"precompute {name}: {len(todo)} of {len(index['regions'])} regions missing", flush=True)
                for i, _ in enumerate(BV.write_regions(self._segment(name), todo, index["limits"], self.root / name, self.workers)):
                    if self._stopping.is_set():
                        return
                    if (i + 1) % 50 == 0:
                        print(f"  {name}: {i + 1}/{len(todo)}", flush=True)
                print(f"precompute {name}: done", flush=True)
        except KeyboardInterrupt:                                    # Ctrl-C reaches the worker processes as well
            pass
        except Exception as e:
            print("precompute failed:", repr(e), flush=True)

    def stop(self):
        self._stopping.set()

    def ensure(self, path):
        """Create the file behind a request path if it is one of the computed kinds and is missing.

        Raises NotAvailable when it cannot exist, and whatever the computation raises when that fails."""
        if (self.root / path).exists():
            return
        for pattern, make in self._makers:
            m = pattern.fullmatch(path)
            if m:
                make(self.root / path, *m.groups())
                return

    def _make_index(self, f, name):
        if name not in self.shown():
            raise NotAvailable(f"segment '{name}' is not shown by this server (shown: {', '.join(self.shown())})")
        with self._lock(f"{name}/index"):
            if not f.exists():
                BV.build_index(self.segments_dir / name, self.root / name, self.workers)

    def _make_overview(self, f, name, kind):
        src = self.segments_dir / name / "pred.png" if kind == "pred" else self.maps_dir / name / f"{kind}.png"
        if not src.exists():
            raise NotAvailable(f"segment '{name}' has no whole-segment map '{kind}'")
        im = cv2.imread(str(src), 0); f.parent.mkdir(parents=True, exist_ok=True); s = BV.OVERVIEW_SCALE
        cv2.imwrite(str(f), cv2.resize(im, (im.shape[1] // s, im.shape[0] // s), interpolation=cv2.INTER_AREA))

    def _make_region(self, f, name, ty, tx, volume):
        ty, tx = int(ty), int(tx)
        if volume not in [v.key for v in BV.volumes(self.segments_dir / name)] + ["down", "pred"]:
            raise NotAvailable(f"unknown volume '{volume}'")
        if not (self.root / name / "index.json").exists():
            raise NotAvailable(f"segment '{name}' has no index.json")
        with self._lock(f"{name}/{ty}_{tx}"):
            if f.exists():
                return
            index = self._index(name)
            if [ty, tx] not in index["regions"]:
                raise NotAvailable(f"segment '{name}' has no region {ty}, {tx}")
            BV.write_region(self._segment(name).job(ty, tx, index["limits"], self.root / name))

    def _index(self, name):
        return json.loads((self.root / name / "index.json").read_text())

    def _segment(self, name):
        with self._lock(name):
            if name not in self._segments:
                if not (self.segments_dir / name / "vol.npy").exists():
                    raise NotAvailable(f"segment '{name}' is not prepared (run scripts/prep_segment.py)")
                self._segments[name] = BV.Segment(self.segments_dir / name)
            return self._segments[name]

    def _lock(self, key):
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())


class Handler(SimpleHTTPRequestHandler):
    """Routes only: /segments.json, then static files of the store's folder, made first when missing."""
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}     # ES modules need it whatever the system's MIME table says

    def do_GET(self):
        path = self.path.split("?")[0].lstrip("/")
        store = self.server.store
        if path == "segments.json":
            return self.reply(200, json.dumps(store.shown()), "application/json")
        try:
            store.ensure(path)
        except NotAvailable as e:
            return self.reply(404, str(e))
        except Exception as e:
            print("failed", path, repr(e), flush=True)
            return self.reply(500, f"{path} could not be computed: {e!r}")
        super().do_GET()

    def reply(self, status, text, content_type="text/plain; charset=utf-8"):
        body = text.encode()
        self.send_response(status); self.send_header("Content-Type", content_type); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class ViewerServer(ThreadingHTTPServer):
    def __init__(self, port, store):
        super().__init__(("127.0.0.1", port), partial(Handler, directory=str(store.root)))
        self.store = store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=DEFAULT, help="segment folders to show, or 'all'")
    ap.add_argument("--precompute", action="store_true", help="compute all missing regions of the shown segments in the background")
    ap.add_argument("--segments", type=Path, default=HERE.parent / "data" / "segments")
    ap.add_argument("--maps", type=Path, default=HERE.parent / "out" / "segments_spex")
    ap.add_argument("--port", type=int, default=8765); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    store = SegmentStore(HERE, a.segments, a.maps, a.names, a.workers)
    miss = [n for n in a.names if n != "all" and n not in store.prepared()]
    if miss:
        print("not prepared (run scripts/prep_segment.py):", miss, "| prepared:", store.prepared(), flush=True)
    store.build_indexes()
    print("segments:", store.shown(), flush=True)
    server = ViewerServer(a.port, store)
    if a.precompute:
        threading.Thread(target=store.precompute, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopping", flush=True)
    finally:
        store.stop(); server.server_close()


if __name__ == "__main__":
    main()
