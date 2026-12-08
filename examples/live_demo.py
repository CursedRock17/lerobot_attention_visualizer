"""Live demo: snap a photo on a phone (or laptop), type an object, see where SmolVLM looks.

Serves one web page from this machine. Open it from any device on the same
network, take or pick a photo, type a phrase such as "Monster Energy Can", and
the page shows the original next to maps A, D and D* (same model and maps as
the report, via eval/attend.py), each map's peak cell and image half, and the
model's verbal answer to "Is the {phrase} on the left or right side of the
image?". Every request is also saved to outputs/live_demo/<timestamp>/.

Usage
-----
    conda activate lav
    python examples/live_demo.py              # then open http://<this machine's IP>:8000
    python examples/live_demo.py --port 8080

Camera access: on a phone the "Take photo" button opens the camera directly
(works over plain http). A laptop webcam needs a secure page, so open the page
as http://localhost:8000 through an SSH tunnel (ssh -L 8000:localhost:8000 <gb10>)
and use "Use webcam".
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval.attend import attend, load_image

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
MAX_UPLOAD = 40 * 1024 * 1024  # a 48 MP phone photo is well under this

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Where does SmolVLM look?</title>
<style>
  body { font: 16px/1.4 system-ui, sans-serif; margin: 0 auto; max-width: 1100px; padding: 16px; color: #1d1d1f; }
  h1 { font-size: 1.3rem; margin: 0 0 4px; }
  p.sub { margin: 0 0 16px; color: #555; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }
  input[type=text] { flex: 1 1 240px; font-size: 1rem; padding: 10px; border: 1px solid #bbb; border-radius: 8px; }
  button, label.btn { font-size: 1rem; padding: 10px 14px; border-radius: 8px; border: 1px solid #2a78d6;
    background: #2a78d6; color: #fff; cursor: pointer; }
  button.alt, label.alt { background: #fff; color: #2a78d6; }
  button:disabled { opacity: .5; cursor: default; }
  #preview, #cam { max-width: 220px; max-height: 220px; border-radius: 8px; display: none; }
  #status { min-height: 1.4em; color: #555; }
  #answer { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 8px; margin: 12px 0; }
  .tile { border: 1px solid #ddd; border-radius: 8px; padding: 10px; }
  .tile b { display: block; font-size: 1.4rem; }
  .tile span { color: #555; font-size: .9rem; }
  #sheet { width: 100%; border-radius: 8px; display: none; }
</style></head><body>
<h1>Where does SmolVLM look?</h1>
<p class="sub">SmolVLM2-500M (SmolVLA's backbone). Prompt: "Where is the &lt;object&gt;?"</p>
<div class="row">
  <input id="phrase" type="text" placeholder="object, e.g. white water bottle" autocomplete="off">
</div>
<div class="row">
  <label class="btn">Take / choose photo
    <input id="file" type="file" accept="image/*" capture="environment" hidden></label>
  <button id="camBtn" class="alt" type="button">Use webcam</button>
  <button id="snapBtn" class="alt" type="button" hidden>Snap</button>
  <button id="go" type="button" disabled>Where is it?</button>
</div>
<div class="row"><img id="preview" alt="photo"><video id="cam" autoplay playsinline muted></video></div>
<div id="status"></div>
<div id="answer"></div>
<img id="sheet" alt="original, A, D and D* attention overlays">
<script>
const $ = id => document.getElementById(id);
let photo = null;  // Blob to upload
function ready() { $("go").disabled = !(photo && $("phrase").value.trim()); }
function show(blob) {
  photo = blob; $("preview").src = URL.createObjectURL(blob); $("preview").style.display = "block"; ready();
}
$("file").onchange = e => { if (e.target.files[0]) show(e.target.files[0]); };
$("phrase").oninput = ready;
$("phrase").onkeydown = e => { if (e.key === "Enter" && !$("go").disabled) $("go").click(); };
// Webcam needs a secure page (https or localhost); hide the button otherwise.
if (!window.isSecureContext || !navigator.mediaDevices) $("camBtn").hidden = true;
$("camBtn").onclick = async () => {
  try {
    $("cam").srcObject = await navigator.mediaDevices.getUserMedia({ video: true });
    $("cam").style.display = "block"; $("snapBtn").hidden = false;
  } catch (err) { $("status").textContent = "webcam unavailable: " + err; }
};
$("snapBtn").onclick = () => {
  const v = $("cam"), c = document.createElement("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight; c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob(show, "image/jpeg", 0.92);
};
function tile(title, value, note) {
  return `<div class="tile"><span>${title}</span><b>${value}</b><span>${note}</span></div>`;
}
$("go").onclick = async () => {
  $("go").disabled = true; $("status").textContent = "running the model (a few seconds)...";
  const t0 = performance.now();
  try {
    const r = await fetch("/attend?phrase=" + encodeURIComponent($("phrase").value.trim()),
                          { method: "POST", body: photo });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.statusText);
    const p = d.peaks, v = d.verbal || {};
    $("answer").innerHTML =
      tile("Model says (verbal)", v.parsed || JSON.stringify(v.raw), v.question || "") +
      tile("D attention points", p["D"].half, "peak cell (row, col) " + p["D"].cell.join(", ")) +
      tile("D* attention points", p["D*"].half, "peak cell " + p["D*"].cell.join(", ")) +
      tile("A (all prompt tokens)", p["A"].half, "peak cell " + p["A"].cell.join(", ") + " (often the sink)");
    $("sheet").src = "data:image/png;base64," + d.sheet_png; $("sheet").style.display = "block";
    $("status").textContent = `"${d.prompt}" - ${((performance.now() - t0) / 1000).toFixed(1)} s`
      + (d.phrase_ok ? "" : " - warning: phrase tokens not found, using all prompt tokens");
  } catch (err) { $("status").textContent = "error: " + err.message; }
  ready();
};
</script></body></html>
"""


class Demo:
    """Holds the model and serializes requests (one forward pass at a time)."""

    def __init__(self, out_root: Path) -> None:
        self.viz = SmolVLMAttention(MODEL_ID)
        self.lock = threading.Lock()
        self.out_root = out_root

    def run(self, data: bytes, phrase: str) -> dict:
        image = load_image(data)
        # The model keeps per-run state (attention, token rows): one caller at a time.
        with self.lock:
            t0 = time.time()
            result, sheet = attend(self.viz, image, phrase, ask=True)
            result["seconds"] = round(time.time() - t0, 2)

        # Keep a record of every live query for the slides / write-up.
        out = self.out_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        Image.fromarray(image).save(out / "photo.jpg", quality=92)
        sheet.save(out / "overlay.png")
        (out / "result.json").write_text(json.dumps({"phrase": phrase, **result}, indent=2))
        print(f"[{result['seconds']} s] {result['prompt']}  D={result['peaks']['D']}  "
              f"verbal={result['verbal']['raw']!r}  -> {out}", flush=True)

        buf = io.BytesIO()
        sheet.save(buf, format="PNG")
        return {**result, "sheet_png": base64.b64encode(buf.getvalue()).decode()}


def make_handler(demo: Demo):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            # Body = the raw image file; the phrase rides in the query string.
            url = urlparse(self.path)
            if url.path != "/attend":
                return self._json(404, {"error": "not found"})
            phrase = parse_qs(url.query).get("phrase", [""])[0].strip()
            size = int(self.headers.get("Content-Length", 0))
            if not phrase or not 0 < size <= MAX_UPLOAD:
                return self._json(400, {"error": "need a phrase and a photo under 40 MB"})
            try:
                self._json(200, demo.run(self.rfile.read(size), phrase))
            except Exception as err:  # report bad images etc. to the page instead of dropping the connection
                self._json(500, {"error": f"{type(err).__name__}: {err}"})

        def log_message(self, fmt, *args) -> None:  # quiet: one line per query is printed by Demo.run
            pass

    return Handler


def lan_ip() -> str:
    """This machine's address on the local network (for the printed URL)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the outgoing interface
            return s.getsockname()[0]
        except OSError:
            return "localhost"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = reachable from other devices on the network")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", type=Path, default=Path("outputs/live_demo"))
    args = ap.parse_args()

    print("loading model...", flush=True)
    demo = Demo(args.out)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(demo))
    print(f"open http://{lan_ip()}:{args.port} on a phone/laptop on this network "
          f"(or http://localhost:{args.port} here). Ctrl-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
