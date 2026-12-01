#!/usr/bin/env python3
"""Serve a live preview of the prism logo, to review its motion without a deploy.

Runs the real praxis/web/src/js/prism.js in real time, in the browser, on one
page with a theme toggle, a 1x/3x zoom, and a readout of how far the logo is
from its anchor (and its depth scale). ``Tethered`` flags the page as an offline export first, so it
shows what the Cloudflare snapshot shows; ``Live`` shows the flying logo of a
live run. Files are served straight from praxis/web/src with caching off, so
an edit shows on the next reload.

  python tools/preview_prism.py                 # http://127.0.0.1:8765
  python tools/preview_prism.py --port 9000
"""

import argparse
import http.server
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_SRC = os.path.join(REPO, "praxis/web/src")

PAGE = """<!doctype html>
<html data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prism preview</title>
<link rel="stylesheet" href="/css/variables.css">
<script>
  const params = new URLSearchParams(location.search);
  const mode = params.get('mode') || 'tethered';
  if (mode === 'tethered') window.PRAXIS_THEME_REGISTRY = { offlineAccent: 'orange' };
  document.documentElement.setAttribute('data-theme', params.get('theme') || 'dark');
</script>
<style>
  body { margin: 0; min-height: 100vh; display: flex; flex-direction: column;
         align-items: center; justify-content: center; gap: 24px;
         background: var(--background); color: var(--text);
         font: 14px system-ui, sans-serif; }
  .stage { width: 140px; height: 140px; display: flex;
           align-items: center; justify-content: center; }
  .stage.zoomed { width: 420px; height: 420px; }
  .logo { width: 140px; height: 140px; }
  .zoomed .logo { transform: scale(3); }
  .bar { display: flex; gap: 8px; }
  .bar button { font: inherit; padding: 6px 12px; border-radius: 6px; cursor: pointer;
                border: 1px solid var(--border); background: transparent; color: var(--text); }
  .bar button.on { border-color: var(--accent); color: var(--accent); }
  .readout { font-family: var(--font-mono, monospace); opacity: 0.7; }
  .hint { opacity: 0.5; font-size: 12px; }
</style>
</head><body>
<div class="bar">
  <button data-mode="tethered">Tethered (snapshot)</button>
  <button data-mode="live">Live</button>
  <button id="theme">Toggle theme</button>
  <button id="zoom" class="on">3x</button>
</div>
<div class="stage zoomed"><div class="logo"><canvas id="prism-canvas"></canvas></div></div>
<div class="readout" id="readout"></div>
<div class="hint">Bursts start ~7s after load, then about once a minute. Reload to restart.</div>
<script type="module">
  import { applyOfflineAccent } from '/js/theme.js';
  applyOfflineAccent();

  const root = document.documentElement;
  const params = new URLSearchParams(location.search);
  const mode = params.get('mode') || 'tethered';
  const go = (changes) => {
    for (const [k, v] of Object.entries(changes)) params.set(k, v);
    return '?' + params.toString();
  };
  document.querySelectorAll('[data-mode]').forEach((b) => {
    b.classList.toggle('on', b.dataset.mode === mode);
    b.onclick = () => { location.search = go({ mode: b.dataset.mode }); };
  });
  document.getElementById('theme').onclick = () => {
    const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);  // prism.js reads this every frame
    history.replaceState(null, '', go({ theme: next }));
  };
  document.getElementById('zoom').onclick = (e) => {
    e.target.classList.toggle('on', document.querySelector('.stage').classList.toggle('zoomed'));
  };

  // Offset from the anchor, in on-site pixels (the logo's 140px frame).
  const readout = document.getElementById('readout');
  let peak = 0;
  (function tick() {
    const g = window.prismGeometry;
    if (g && g.turbulentCenterX !== undefined) {
      const offset = Math.hypot(g.turbulentCenterX - g.centerX, g.turbulentCenterY - g.centerY);
      peak = Math.max(peak, offset);
      readout.textContent = `offset ${offset.toFixed(1)}px · peak ${peak.toFixed(1)}px`
        + ` · depth ${(g.depthScale ?? 1).toFixed(2)}x`;
    }
    requestAnimationFrame(tick);
  })();
</script>
<script type="module" src="/js/prism.js"></script>
</body></html>
"""


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_SRC, **kwargs)

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Prism preview: http://127.0.0.1:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
