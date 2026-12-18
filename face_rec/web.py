"""Passive HTTP MJPEG + telemetry dashboard for debugging face_rec in any host loop."""

from __future__ import annotations

import json
import math
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np

from .types import FaceObservation, FrameResult

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>FACE DETECTION &amp; TRACKING RESULTS</title>
<style>
  :root{--bg:#f3f3f3;--panel:#ffffff;--head:#f8f8f8;--border:#e2e2e2;--text:#1f2328;--muted:#616161;--accent:#005fb8}
  *{box-sizing:border-box}
  body{margin:0;padding:14px;font-family:"Segoe UI",-apple-system,BlinkMacSystemFont,sans-serif;background:var(--bg);color:var(--text);font-size:14px}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:8px;overflow:hidden}
  .stack{display:flex;flex-direction:column;gap:10px;max-width:1280px;margin:0 auto}
  .tables{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start}
  .tables>.card{min-width:0}
  @media(max-width:640px){.tables{grid-template-columns:1fr}}
  .title{padding:8px 12px;font-size:11px;font-weight:600;color:var(--muted);background:var(--head);border-bottom:1px solid var(--border);text-transform:uppercase;letter-spacing:.05em;display:flex;justify-content:space-between;align-items:center}
  .topbar{width:100%;display:flex;justify-content:flex-end;align-items:center;gap:10px;font-size:13px;font-variant-numeric:tabular-nums;padding-right:1px}
  .res{color:var(--muted)}
  .proc{color:var(--accent);font-weight:600}
  img{width:100%;max-height:62vh;object-fit:contain;display:block;background:#111}
  .tbl-wrap{overflow-x:auto}
  table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
  th,td{padding:6px 6px;text-align:left;border-bottom:1px solid #efefef;white-space:nowrap}
  th:first-child,td:first-child{padding-left:10px} th:last-child,td:last-child{padding-right:10px}
  th{color:var(--muted);font-size:11px;font-weight:600;background:#fafafa}
  th.num,td.num{text-align:right}
  tbody tr:last-child td{border-bottom:0}
  tr.dim{opacity:.42} td.empty{color:var(--muted);text-align:center;padding:12px;font-size:12px}
  .badge{display:inline-flex;align-items:center;gap:5px;padding:1px 7px;border-radius:999px;font-size:12px;font-weight:600;background:#f4f5f7;border:1px solid #d8dee4;color:var(--text)}
  .dot{width:7px;height:7px;border-radius:50%;flex-shrink:0;border:1px solid rgba(0,0,0,.18)}
</style>
</head>
<body>
<div class="stack">
  <div class="topbar">
    <span id="res" class="res"></span>
    <strong id="proc" class="proc">0 ms</strong>
  </div>
  <div class="card"><img src="/stream" alt="Live camera stream"></div>
  <div class="tables">
    <div class="card">
      <div class="title">Known <span id="kcnt">0</span></div>
      <div id="known"></div>
    </div>
    <div class="card">
      <div class="title">Unknown <span id="gcnt">0</span></div>
      <div id="guests"></div>
    </div>
  </div>
</div>
<script>
const fmt=v=>`${v>=0?'+':''}${v.toFixed(1)}&deg;`;
const fsim=v=>v==null?'&mdash;':Number(v).toFixed(2);
const tbl=(items,empty,withScore)=>{
  const cols=withScore?6:5;
  return `<div class="tbl-wrap"><table><thead><tr><th>ID</th><th>Identity</th>${withScore?'<th class="num">Score</th>':''}<th class="num">Azimuth</th><th class="num">Elevation</th><th class="num">Dist</th></tr></thead><tbody>`
    +(items.length
      ?items.map(t=>`<tr class="${t.active===false?'dim':''}"><td>#${t.track_id}</td><td><span class="badge"><span class="dot" style="background:${t.color}"></span>${t.identity}</span></td>${withScore?`<td class="num">${fsim(t.similarity)}</td>`:''}<td class="num">${fmt(t.azimuth_deg)}</td><td class="num">${fmt(t.elevation_deg)}</td><td class="num">${Math.round(t.distance_proxy_px)} px</td></tr>`).join('')
      :`<tr><td colspan="${cols}" class="empty">${empty}</td></tr>`)
    +`</tbody></table></div>`;
};
async function poll(){try{const r=await fetch('/api/telemetry',{cache:'no-store'});if(!r.ok)return;const d=await r.json();
proc.textContent=`${Math.round(d.proc_ms)} ms`;
if(d.width&&d.height)res.textContent=`${d.width}x${d.height}`;
const k=d.targets.filter(t=>t.is_known),g=d.targets.filter(t=>!t.is_known);
const ka=k.filter(t=>t.active!==false).length;
kcnt.textContent=k.length?`${ka}/${k.length}`:'0';gcnt.textContent=g.length;
known.innerHTML=tbl(k,'No known faces',true);guests.innerHTML=tbl(g,'No guests in frame',false);}catch{}}
setInterval(poll,350);poll();
</script>
</body>
</html>
"""

_KNOWN_PALETTE = (
    (70, 220, 100),   # first recognized person: green (BGR)
    (255, 190, 40),   # sky blue
    (40, 175, 255),   # orange
    (235, 105, 255),  # magenta
    (50, 235, 235),   # yellow
    (230, 225, 40),   # cyan
)
_GUEST_PALETTE = (
    (255, 190, 40), (40, 175, 255), (235, 105, 255), (230, 225, 40),
    (110, 110, 255), (255, 120, 130), (50, 235, 235),
)
_GRAY_BGR = (210, 210, 210)
_LM_COLORS = ((255, 220, 0), (255, 220, 0), (0, 220, 255), (200, 120, 255), (200, 120, 255))


def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    return f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"


def _face_color_bgr(face: FaceObservation, minimal: bool, known_order: dict[str, int]) -> tuple[int, int, int]:
    if face.is_known:
        idx = known_order.setdefault(face.identity, len(known_order))
        return _KNOWN_PALETTE[idx % len(_KNOWN_PALETTE)]
    if minimal:
        return _GRAY_BGR
    return _GUEST_PALETTE[((face.guest_id or face.track_id) - 1) % len(_GUEST_PALETTE)]


def _draw_label(img: np.ndarray, text: str, x: int, y_base: int, color: tuple[int, int, int], scale: float = 0.45) -> None:
    font, pad = cv2.FONT_HERSHEY_SIMPLEX, 3
    (tw, th), bl = cv2.getTextSize(text, font, scale, 1)
    h, w = img.shape[:2]
    x = max(2, min(x, max(2, w - tw - pad * 2 - 2)))
    y_base = max(th + pad + 2, min(y_base, h - bl - 2))
    cv2.rectangle(img, (x, y_base - th - pad), (x + tw + pad * 2, y_base + bl + pad), (15, 20, 25), -1)
    cv2.putText(img, text, (x + pad, y_base), font, scale, color, 1, cv2.LINE_AA)


def draw_overlay(
    frame_bgr: np.ndarray,
    result: FrameResult,
    *,
    cx: float | None = None,
    cy: float | None = None,
    minimal: bool = False,
    known_order: dict[str, int] | None = None,
) -> np.ndarray:
    """Render optical crosshair, rejected/active bboxes, 5 keypoints, ROS angles, and distance proxy."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    ocx = w / 2.0 if cx is None else cx
    ocy = h / 2.0 if cy is None else cy
    cv2.drawMarker(vis, (int(round(ocx)), int(round(ocy))), (255, 255, 255), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)

    gray = (190, 190, 190)
    for rej in result.rejected:
        rx, ry, rw, rh = (int(round(v)) for v in rej.bbox)
        cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), gray, 1, cv2.LINE_AA)
        if not minimal:
            _draw_label(vis, f"{rej.reason} {rej.confidence:.2f}", rx, ry - 5, gray, 0.40)

    order = known_order if known_order is not None else {}
    for face in result.faces:
        x, y, bw, bh = (int(round(v)) for v in face.bbox)
        color = _face_color_bgr(face, minimal, order)
        if not face.is_known and minimal:
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), gray, 1, cv2.LINE_AA)
            continue

        cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 2, cv2.LINE_AA)
        if minimal:
            _draw_label(vis, f"ID:{face.track_id} {face.identity}", x, y - 6, color, 0.48)
            continue

        if face.landmarks.shape == (5, 2):
            for idx, pt in enumerate(face.landmarks):
                cv2.circle(vis, (int(round(float(pt[0]))), int(round(float(pt[1])))), 3, _LM_COLORS[idx], -1, cv2.LINE_AA)
        cv2.drawMarker(
            vis, (int(round(face.face_center[0])), int(round(face.face_center[1]))),
            (255, 255, 255), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA,
        )
        az_deg, el_deg = math.degrees(face.azimuth_rad), math.degrees(face.elevation_rad)
        tag = f"ID:{face.track_id} {face.identity} ({face.confidence:.2f})" + (" [F]" if face.is_frontal else "")
        metrics = f"Az:{az_deg:+.1f}deg El:{el_deg:+.1f}deg D:{face.distance_proxy_px:.0f}px"
        _draw_label(vis, tag, x, y - 6, color, 0.48)
        _draw_label(vis, metrics, x, min(h - 6, y + bh + 16), (240, 240, 240), 0.44)

    return vis


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _SharedVisualState:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._stopped = False
        self._stream_clients = 0
        self._telemetry: dict[str, Any] = {"proc_ms": 0.0, "width": 0, "height": 0, "targets": []}

    def needs_jpeg(self) -> bool:
        with self._cond:
            return self._stream_clients > 0 or self._jpeg is None

    def add_stream_client(self, delta: int) -> None:
        with self._cond:
            self._stream_clients = max(0, self._stream_clients + delta)

    def update(self, jpeg: bytes | None, telemetry: dict[str, Any]) -> None:
        with self._cond:
            self._telemetry = telemetry
            if jpeg is not None:
                self._jpeg = jpeg
                self._seq += 1
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def wait_for_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes | None, bool]:
        with self._cond:
            if not self._stopped and self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._seq, self._jpeg, self._stopped

    def telemetry_json(self) -> bytes:
        with self._cond:
            return json.dumps(self._telemetry).encode("utf-8")


def _make_handler(state: _SharedVisualState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def _send(self, content_type: str, body: bytes, no_store: bool = False) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            if no_store:
                self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send("text/html; charset=utf-8", _DASHBOARD_HTML.encode("utf-8"))
            elif path == "/api/telemetry":
                self._send("application/json", state.telemetry_json(), no_store=True)
            elif path == "/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last_seq = -1
                state.add_stream_client(1)
                try:
                    while True:
                        seq, jpeg, stopped = state.wait_for_frame(last_seq)
                        if stopped:
                            return
                        if jpeg is None or seq == last_seq:
                            continue
                        last_seq = seq
                        hdr = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        self.wfile.write(hdr + jpeg + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                    return
                finally:
                    state.add_stream_client(-1)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


class WebDashboard:
    """Optional passive MJPEG + JSON web monitor fed by `push(frame_bgr, result)`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000, *, jpeg_quality: int = 80, minimal: bool = False) -> None:
        self.host = host
        self.port = port
        self.jpeg_quality = jpeg_quality
        self.minimal = minimal
        self._state = _SharedVisualState()
        self._known_order: dict[str, int] = {}
        self._known_roster: dict[str, dict[str, Any]] = {}
        self._proc_ms_ema = 0.0
        self._server = _ReusableThreadingHTTPServer((host, port), _make_handler(self._state))
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> WebDashboard:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._state.stop()
        if self._thread.is_alive():
            self._server.shutdown()
        self._server.server_close()

    def push(self, frame_bgr: np.ndarray, result: FrameResult, *, cx: float | None = None, cy: float | None = None) -> np.ndarray | None:
        """Update dashboard telemetry and JPEG stream from a processed frame."""
        self._proc_ms_ema = result.proc_ms if self._proc_ms_ema <= 0.0 else (0.9 * self._proc_ms_ema + 0.1 * result.proc_ms)

        for item in self._known_roster.values():
            item["active"] = False
        guest_targets: list[dict[str, Any]] = []
        for f in result.faces:
            row = {
                "track_id": f.track_id,
                "identity": f.identity,
                "is_known": f.is_known,
                "active": True,
                "color": _bgr_to_hex(_face_color_bgr(f, self.minimal, self._known_order)),
                "azimuth_deg": round(math.degrees(f.azimuth_rad), 2),
                "elevation_deg": round(math.degrees(f.elevation_rad), 2),
                "distance_proxy_px": round(f.distance_proxy_px, 1),
                "confidence": round(f.confidence, 3),
                "similarity": round(float(f.similarity), 3),
            }
            if f.is_known:
                self._known_roster[f.identity] = row
            else:
                guest_targets.append(row)

        sorted_known = sorted(self._known_roster.values(), key=lambda x: x["identity"].lower())
        telemetry = {
            "proc_ms": round(self._proc_ms_ema, 1),
            "width": result.width,
            "height": result.height,
            "rejected_count": len(result.rejected),
            "targets": sorted_known + guest_targets,
        }

        annotated: np.ndarray | None = None
        jpeg: bytes | None = None
        if self._state.needs_jpeg():
            annotated = draw_overlay(frame_bgr, result, cx=cx, cy=cy, minimal=self.minimal, known_order=self._known_order)
            ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if ok:
                jpeg = encoded.tobytes()

        self._state.update(jpeg, telemetry)
        return annotated
