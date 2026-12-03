"""Local STL to Vectric V3M app.

Run from this folder::

    python3 app.py

Then open the address it prints. The page previews the relief and writes a
``.v3m`` file. Coordinates in the STL are treated as millimetres.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from relief import DEFAULT_RESOLUTION, FACES, TURNS, Relief, ReliefError, build_relief
from stl_mesh import StlError, load_stl
from v3m_format import write_v3m

def _app_dir() -> Path:
    """Folder that holds ``web/index.html``.

    A frozen Windows build unpacks that file next to the executable's
    temporary copy. A normal run uses this source file's folder.
    """
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent


HERE = _app_dir()
PAGE = HERE / "web" / "index.html"
MAX_STL_BYTES = 32 * 1024 * 1024

_state_lock = threading.Lock()
_state: dict = {"tris": None, "name": "relief", "triangles": 0}


def reset_state() -> None:
    with _state_lock:
        _state["tris"] = None
        _state["name"] = "relief"
        _state["triangles"] = 0


def _store_stl(data: bytes, name: str, progress=None) -> dict:
    def reading(fraction: float) -> None:
        if progress is not None:
            progress(0.02 + 0.18 * fraction, "Reading STL")

    tris = load_stl(data, reading)
    safe = Path(name).name or "relief.stl"
    with _state_lock:
        _state["tris"] = tris
        _state["name"] = safe
        _state["triangles"] = int(tris.shape[0])

    def building(fraction: float) -> None:
        if progress is not None:
            progress(0.22 + 0.78 * fraction, "Building relief")

    relief = build_relief(tris, "+Z", 0, resolution=DEFAULT_RESOLUTION, zero_mm=0.0, progress=building)
    payload = _relief_json(relief)
    payload["name"] = safe
    payload["triangles"] = int(tris.shape[0])
    payload["face"] = "+Z"
    payload["turn"] = 0
    return payload


def _current_tris() -> tuple[np.ndarray, str, int]:
    with _state_lock:
        tris = _state["tris"]
        name = _state["name"]
        count = _state["triangles"]
    if tris is None:
        raise ReliefError("Open an STL first.")
    return tris, name, count


def _relief_from_body(body: dict, progress=None) -> Relief:
    tris, _name, _count = _current_tris()
    face = str(body.get("face", "+Z"))
    turn = int(body.get("turn", 0))
    tilt_x = body.get("tilt_x", 0)
    tilt_y = body.get("tilt_y", 0)
    resolution = int(body.get("resolution", DEFAULT_RESOLUTION))
    zero = float(body.get("zero_mm", 0))
    common = {
        "tilt_x": tilt_x,
        "tilt_y": tilt_y,
        "resolution": resolution,
        "progress": progress,
    }
    if body.get("natural"):
        return build_relief(tris, face, turn, zero_mm=0.0, **common)
    depth = body.get("depth_mm")
    depth_mm = None if depth is None else float(depth)
    if body.get("driver") == "height":
        return build_relief(
            tris,
            face,
            turn,
            height_mm=float(body["height_mm"]),
            depth_mm=depth_mm,
            zero_mm=zero,
            **common,
        )
    return build_relief(
        tris,
        face,
        turn,
        width_mm=float(body["width_mm"]),
        depth_mm=depth_mm,
        zero_mm=zero,
        **common,
    )


def _relief_json(relief: Relief) -> dict:
    raw = np.ascontiguousarray(relief.heights, dtype="<f4").tobytes()
    return {
        "width_mm": relief.width_mm,
        "height_mm": relief.height_mm,
        "depth_mm": relief.depth_mm,
        "relief_z_mm": relief.relief_z_mm,
        "zero_mm": relief.zero_mm,
        "nx": relief.nx,
        "ny": relief.ny,
        "natural_x": relief.natural_x,
        "natural_y": relief.natural_y,
        "natural_z": relief.natural_z,
        "heights_b64": base64.b64encode(raw).decode("ascii"),
        "warning": (
            "This mesh is flat in Z, so the relief height is 0 mm."
            if relief.natural_z <= 1e-9
            else ""
        ),
    }


def _export_name(stl_name: str) -> str:
    stem = Path(stl_name).stem or "relief"
    cleaned = "".join(ch if ch.isalnum() or ch in " ._-" else "_" for ch in stem).strip()
    return (cleaned or "relief") + ".v3m"


class AppHandler(BaseHTTPRequestHandler):
    server_version = "stl-to-v3m"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s\n" % (fmt % args))

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            data = PAGE.read_bytes()
            self._send(200, "text/html; charset=utf-8", data)
            return
        if path == "/favicon.ico":
            self._send(204, "image/x-icon", b"")
            return
        self._send(404, "text/plain; charset=utf-8", b"Not found")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        self._streaming = False
        try:
            if path == "/api/open":
                self._open()
            elif path == "/api/preview":
                self._preview()
            elif path == "/api/export":
                self._export()
            else:
                self._send(404, "text/plain; charset=utf-8", b"Not found")
        except (StlError, ReliefError, ValueError, KeyError, json.JSONDecodeError) as exc:
            if self._streaming:
                self._event({"error": str(exc)})
                self._end_stream()
            else:
                self._send_json(400, {"error": str(exc)})

    def _open(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_STL_BYTES:
            raise StlError("Choose an STL under 32 MB.")
        data = self.rfile.read(length)
        name = self.headers.get("X-Filename", "model.stl")
        self._begin_stream()
        self._event({"progress": 0.01, "step": "Reading STL"})
        payload = _store_stl(data, name, self._report)
        payload["progress"] = 1
        payload["step"] = "Building relief"
        self._event(payload)
        self._end_stream()

    def _preview(self) -> None:
        body = self._json()
        self._begin_stream()
        self._event({"progress": 0.01, "step": "Building relief"})
        relief = _relief_from_body(body, self._progress("Building relief", start=0.02, span=0.96))
        _tris, name, count = _current_tris()
        payload = _relief_json(relief)
        payload["name"] = name
        payload["triangles"] = count
        payload["face"] = str(body.get("face", "+Z"))
        payload["turn"] = int(body.get("turn", 0))
        payload["tilt_x"] = int(body.get("tilt_x", 0))
        payload["tilt_y"] = int(body.get("tilt_y", 0))
        payload["progress"] = 1
        payload["step"] = "Building relief"
        self._event(payload)
        self._end_stream()

    def _export(self) -> None:
        body = self._json()
        self._begin_stream()
        self._event({"progress": 0.01, "step": "Building relief"})
        relief = _relief_from_body(body, self._progress("Building relief", start=0.02, span=0.62))
        _tris, name, _count = _current_tris()

        def writing(fraction: float) -> None:
            self._progress("Writing V3M", start=0.66, span=0.33)(fraction)

        blob = write_v3m(relief.heights, relief.width_mm, relief.height_mm, relief.relief_z_mm, writing)
        filename = _export_name(name)
        self._event(
            {
                "progress": 1,
                "step": "Writing V3M",
                "filename": filename,
                "file_b64": base64.b64encode(blob).decode("ascii"),
            }
        )
        self._end_stream()

    def _progress(self, step: str, start: float = 0.0, span: float = 1.0):
        def report(fraction: float) -> None:
            self._report(start + span * float(fraction), step)

        return report

    def _report(self, fraction: float, step: str) -> None:
        percent = int(float(fraction) * 100)
        if percent == getattr(self, "_last_percent", -1) and step == getattr(self, "_last_step", None):
            return
        self._last_percent = percent
        self._last_step = step
        self._event({"progress": round(float(fraction), 4), "step": step})

    def _begin_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self._streaming = True
        self._last_percent = -1
        self._last_step = None

    def _event(self, payload: dict) -> None:
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self.wfile.write(b"%X\r\n" % len(line))
        self.wfile.write(line)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def _end_stream(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self._streaming = False

    def _json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_000_000:
            raise ValueError("The request had no settings.")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self._send(status, "application/json", data)

    def _send(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if data:
            self.wfile.write(data)


def serve(port: int, open_browser: bool) -> None:
    reset_state()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), AppHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"STL to V3M is at {url}")
    print("Leave this running, then use Open STL in the page. Ctrl+C stops it.")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


def _pyramid() -> np.ndarray:
    """10 mm square base, 8 mm apex, used by --demo."""
    corners = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0), (0.0, 10.0, 0.0)]
    apex = (5.0, 5.0, 8.0)
    faces = [
        (corners[0], corners[1], corners[2]),
        (corners[0], corners[2], corners[3]),
    ]
    for index in range(4):
        faces.append((corners[index], corners[(index + 1) % 4], apex))
    return np.asarray(faces, dtype=np.float64)


def export_file(stl_path: Path, out_path: Path, args: argparse.Namespace) -> Relief:
    tris = load_stl(stl_path.read_bytes())
    relief = _relief_from_args(tris, args)
    out_path.write_bytes(write_v3m(relief.heights, relief.width_mm, relief.height_mm, relief.relief_z_mm))
    return relief


def _relief_from_args(tris: np.ndarray, args: argparse.Namespace) -> Relief:
    kwargs: dict = {
        "resolution": args.resolution,
        "zero_mm": args.zero,
    }
    if args.depth is not None:
        kwargs["depth_mm"] = args.depth
    if args.width is not None:
        kwargs["width_mm"] = args.width
    elif args.height is not None:
        kwargs["height_mm"] = args.height
    return build_relief(tris, args.face, args.turn, tilt_x=args.tilt_x, tilt_y=args.tilt_y, **kwargs)


def _print_relief(path: Path, relief: Relief) -> None:
    print(
        f"Wrote {path}  grid {relief.nx} x {relief.ny}  "
        f"size {relief.width_mm:.3f} x {relief.height_mm:.3f} x {relief.relief_z_mm:.3f} mm"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert an STL mesh to a Vectric V3M relief.")
    parser.add_argument("--port", type=int, default=8765, help="local port (default 8765)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    parser.add_argument("--demo", metavar="OUT.v3m", help="write a 10 mm pyramid and exit")
    parser.add_argument("--export", nargs=2, metavar=("IN.stl", "OUT.v3m"), help="convert one STL and exit")
    parser.add_argument("--width", type=float, help="width in mm; height keeps the proportions")
    parser.add_argument("--height", type=float, help="height in mm, used when --width is omitted")
    parser.add_argument("--depth", type=float, help="Z depth in mm, scaled on its own")
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION, help="cells on the longest side")
    parser.add_argument("--face", default="+Z", choices=FACES, help="which face points up")
    parser.add_argument("--turn", type=int, default=0, choices=TURNS, help="extra quarter-turns about Z")
    parser.add_argument("--tilt-x", type=int, default=0, help="extra rotation about X, in whole degrees")
    parser.add_argument("--tilt-y", type=int, default=0, help="extra rotation about Y, in whole degrees")
    parser.add_argument("--zero", type=float, default=0.0, help="zero plane, mm above the lowest point")
    args = parser.parse_args(argv)

    if args.demo:
        out = Path(args.demo)
        relief = _relief_from_args(_pyramid(), args)
        out.write_bytes(write_v3m(relief.heights, relief.width_mm, relief.height_mm, relief.relief_z_mm))
        _print_relief(out, relief)
        return
    if args.export:
        src, dest = Path(args.export[0]), Path(args.export[1])
        relief = export_file(src, dest, args)
        _print_relief(dest, relief)
        return
    serve(args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
