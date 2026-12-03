"""Header, grid and STL checks for the V3M writer. VCarve itself is not run."""

from __future__ import annotations

import base64
import io
import json
import struct
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np
import olefile

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import AppHandler, reset_state  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402
from relief import ReliefError, build_relief, grid_shape  # noqa: E402
from stl_mesh import load_stl  # noqa: E402
from v3m_format import FULL_HEIGHT_CODE, parse_version_size, parse_view_data, write_v3m  # noqa: E402


def plate(z: float, size: float = 10.0) -> np.ndarray:
    """A square top at ``z`` mm over a base at 0, so the relief height is ``z``."""
    s = size
    return np.array(
        [
            [[0, 0, z], [s, 0, z], [s, s, z]],
            [[0, 0, z], [s, s, z], [0, s, z]],
            [[0, 0, 0], [s, 0, 0], [0, s, 0]],
        ],
        dtype=np.float64,
    )


def write_binary_stl(tris: np.ndarray) -> bytes:
    records = [b"\x00" * 80, struct.pack("<I", len(tris))]
    for tri in tris:
        records.append(struct.pack("<3f", 0, 0, 1))
        for vertex in tri:
            records.append(struct.pack("<3f", *vertex))
        records.append(struct.pack("<H", 0))
    return b"".join(records)


def write_ascii_stl(tris: np.ndarray) -> bytes:
    lines = ["solid test"]
    for tri in tris:
        lines.append("  facet normal 0 0 1")
        lines.append("    outer loop")
        for vertex in tri:
            lines.append(f"      vertex {vertex[0]} {vertex[1]} {vertex[2]}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid test")
    return ("\n".join(lines) + "\n").encode("utf-8")


class ReliefTests(unittest.TestCase):
    def test_flat_square_fills_every_cell(self):
        relief = build_relief(plate(4.0), resolution=10)
        self.assertEqual((relief.nx, relief.ny), (10, 10))
        self.assertAlmostEqual(relief.width_mm, 10.0)
        self.assertAlmostEqual(relief.height_mm, 10.0)
        self.assertAlmostEqual(relief.relief_z_mm, 4.0, places=4)
        self.assertTrue(np.allclose(relief.heights, 4.0))

    def test_zero_plane_drops_the_base(self):
        relief = build_relief(plate(4.0), resolution=10, zero_mm=1.5)
        self.assertAlmostEqual(relief.relief_z_mm, 2.5, places=4)
        self.assertTrue(np.allclose(relief.heights, 2.5))

    def test_zero_plane_reuses_the_raster(self):
        import relief as relief_module

        mesh = plate(4.0, 20.0)
        calls = {"n": 0}
        original = relief_module._rasterize_pooled

        def counted(*args, **kwargs):
            calls["n"] += 1
            return original(*args, **kwargs)

        relief_module._rasterize_pooled = counted
        try:
            cold = build_relief(mesh.copy(), width_mm=30, depth_mm=5, resolution=24, zero_mm=1.25)
            first = build_relief(mesh, width_mm=30, depth_mm=5, resolution=24, zero_mm=0)
            self.assertEqual(calls["n"], 2)
            warm = build_relief(mesh, width_mm=30, depth_mm=5, resolution=24, zero_mm=1.25)
            self.assertEqual(calls["n"], 2)
            self.assertTrue(np.array_equal(warm.heights, cold.heights))
            self.assertEqual(warm.relief_z_mm, cold.relief_z_mm)
            self.assertEqual(warm.zero_mm, 1.25)
            deeper = build_relief(mesh, width_mm=30, depth_mm=8, resolution=24, zero_mm=1.25)
            self.assertEqual(calls["n"], 3)
            self.assertGreater(deeper.relief_z_mm, warm.relief_z_mm)
        finally:
            relief_module._rasterize_pooled = original

    def test_small_and_dense_splats_match(self):
        import relief as relief_module

        slope = np.array(
            [
                [[0, 0, 0], [12, 0, 1], [0, 9, 4]],
                [[12, 0, 1], [12, 9, 3], [0, 9, 4]],
                [[-2, -1, 0.5], [3, -1, 2], [-2, 4, 1]],
            ],
            dtype=np.float64,
        )
        saved = relief_module._SMALL_SPAN
        try:
            relief_module._SMALL_SPAN = 0
            dense = build_relief(slope.copy(), resolution=48, zero_mm=0.2)
            relief_module._SMALL_SPAN = 10_000
            small = build_relief(slope.copy(), resolution=48, zero_mm=0.2)
        finally:
            relief_module._SMALL_SPAN = saved
        self.assertTrue(np.array_equal(dense.heights, small.heights))

    def test_width_locks_proportions_and_depth_is_separate(self):
        # 10 x 5 mm footprint, 4 mm tall.
        tris = np.array(
            [
                [[0, 0, 4], [10, 0, 4], [10, 5, 4]],
                [[0, 0, 4], [10, 5, 4], [0, 5, 4]],
                [[0, 0, 0], [10, 0, 0], [0, 5, 0]],
            ],
            dtype=np.float64,
        )
        relief = build_relief(tris, width_mm=20, depth_mm=6, resolution=10)
        self.assertAlmostEqual(relief.width_mm, 20.0)
        self.assertAlmostEqual(relief.height_mm, 10.0)
        self.assertAlmostEqual(relief.depth_mm, 6.0)
        self.assertTrue(np.allclose(relief.heights, 6.0))

    def test_height_driver(self):
        tris = plate(1.0)
        tris = tris.copy()
        tris[..., 1] *= 0.5  # 10 x 5
        relief = build_relief(tris, height_mm=20, resolution=10)
        self.assertAlmostEqual(relief.height_mm, 20.0)
        self.assertAlmostEqual(relief.width_mm, 40.0)

    def test_resolution_cap_and_longest_side(self):
        self.assertEqual(grid_shape(20, 10, 5000), (400, 200))
        self.assertEqual(grid_shape(10, 30, 10), (3, 10))

    def test_empty_cells_stay_at_the_base(self):
        # Only the triangle x + y <= 10 is present, so the far corner is empty.
        tris = np.array(
            [
                [[0, 0, 4], [10, 0, 4], [0, 10, 4]],
                [[10, 10, 0], [10, 9, 0], [9, 10, 0]],
            ],
            dtype=np.float64,
        )
        relief = build_relief(tris, resolution=10)
        self.assertAlmostEqual(float(relief.heights[1, 1]), 4.0, places=3)
        self.assertEqual(float(relief.heights[8, 8]), 0.0)

    def test_face_up_and_quarter_turn(self):
        tris = np.array([[[0, 0, 0], [4, 0, 0], [0, 6, 10]]], dtype=np.float64)
        standing = build_relief(tris, "+Z", 0, resolution=8)
        self.assertAlmostEqual(standing.natural_x, 4.0)
        self.assertAlmostEqual(standing.natural_y, 6.0)
        self.assertAlmostEqual(standing.natural_z, 10.0)
        on_side = build_relief(tris, "+X", 0, resolution=8)
        self.assertAlmostEqual(on_side.natural_z, 4.0)
        self.assertAlmostEqual(on_side.natural_x, 10.0)
        turned = build_relief(tris, "+Z", 90, resolution=8)
        self.assertAlmostEqual(turned.natural_x, 6.0)
        self.assertAlmostEqual(turned.natural_y, 4.0)

    def test_tilt_about_x_and_y_in_whole_degrees(self):
        tris = np.array([[[0, 0, 0], [4, 0, 0], [0, 6, 10]]], dtype=np.float64)
        pitched = build_relief(tris, "+Z", 0, tilt_x=90, resolution=8)
        face_y = build_relief(tris, "+Y", 0, resolution=8)
        self.assertAlmostEqual(pitched.natural_x, face_y.natural_x)
        self.assertAlmostEqual(pitched.natural_y, face_y.natural_y)
        self.assertAlmostEqual(pitched.natural_z, face_y.natural_z)
        rolled = build_relief(tris, "+Z", 0, tilt_y=-90, resolution=8)
        face_x = build_relief(tris, "+X", 0, resolution=8)
        self.assertAlmostEqual(rolled.natural_x, face_x.natural_x)
        self.assertAlmostEqual(rolled.natural_y, face_x.natural_y)
        self.assertAlmostEqual(rolled.natural_z, face_x.natural_z)
        flat = np.array([[[0, 0, 0], [10, 0, 0], [0, 4, 0]]], dtype=np.float64)
        tilted = build_relief(flat, tilt_y=45, resolution=8)
        half = 10 / np.sqrt(2)
        self.assertAlmostEqual(tilted.natural_x, half, places=5)
        self.assertAlmostEqual(tilted.natural_y, 4.0, places=5)
        self.assertAlmostEqual(tilted.natural_z, half, places=5)
        self.assertGreater(tilted.relief_z_mm, 0.0)
        with self.assertRaises(ReliefError):
            build_relief(tris, tilt_x=12.5)


class StlTests(unittest.TestCase):
    def test_binary_and_ascii_match(self):
        tris = plate(3.0)
        binary = load_stl(write_binary_stl(tris))
        ascii_mesh = load_stl(write_ascii_stl(tris))
        self.assertEqual(binary.shape, (3, 3, 3))
        self.assertTrue(np.allclose(binary, tris))
        self.assertTrue(np.allclose(ascii_mesh, tris))

    def test_ascii_scientific_notation(self):
        text = b"""solid s
  facet normal 0 0 1
    outer loop
      vertex 0 0 1.5e1
      vertex 2.0 0 1.5e1
      vertex 0 2.0 1.5e1
    endloop
  endfacet
endsolid s
"""
        loaded = load_stl(text)
        self.assertEqual(loaded.shape[0], 1)
        self.assertAlmostEqual(float(loaded[0, 0, 2]), 15.0)

    def test_binary_header_may_say_solid(self):
        body = write_binary_stl(plate(1.0))
        header = b"solid this is actually binary".ljust(80, b" ")
        loaded = load_stl(header + body[80:])
        self.assertEqual(loaded.shape, (3, 3, 3))


class V3mTests(unittest.TestCase):
    def test_small_grid_round_trip_through_ole(self):
        self._round_trip(nx=8, ny=6, height=2.5)

    def test_grid_larger_than_the_mini_stream_cutoff(self):
        # Large enough that the inflated grid is well past the 4096-byte mini cutoff.
        self._round_trip(nx=40, ny=30, height=7.0)

    def _round_trip(self, nx: int, ny: int, height: float) -> None:
        grid = np.linspace(0, height, nx * ny, dtype=np.float32).reshape(ny, nx)
        blob = write_v3m(grid, width_mm=12.5, height_mm=8.0, depth_mm=height)
        self.assertTrue(blob.startswith(bytes.fromhex("D0CF11E0A1B11AE1")))
        ole = olefile.OleFileIO(io.BytesIO(blob))
        try:
            names = {"/".join(path) for path in ole.listdir()}
            self.assertEqual(
                names,
                {
                    "ReliefData/ViewData",
                    "VectorData/Boundary",
                    "VersionData/Version",
                    "PreviewData/Preview3D_PNG",
                },
            )
            view = ole.openstream("ReliefData/ViewData").read()
            self.assertEqual(view[4:6], b"\x78\x9c")
            version = ole.openstream("VersionData/Version").read()
            parsed_nx, parsed_ny, width, height_mm, origin_x, origin_y = parse_version_size(version)
            zmin, zmax, parsed = parse_view_data(view, parsed_nx, parsed_ny)
            self.assertEqual((parsed_nx, parsed_ny), (nx, ny))
            self.assertEqual(parsed.shape, (ny, nx))
            self.assertAlmostEqual(width, 12.5)
            self.assertAlmostEqual(height_mm, 8.0)
            self.assertAlmostEqual(origin_x, -6.25)
            self.assertAlmostEqual(origin_y, -4.0)
            self.assertAlmostEqual(zmin, 0.0)
            self.assertAlmostEqual(zmax, height, places=5)
            self.assertTrue(np.allclose(parsed, grid, atol=height / FULL_HEIGHT_CODE + 1e-4))
            boundary = ole.openstream("VectorData/Boundary").read()
            self.assertIn(b"vdLineSpan", boundary)
            preview = ole.openstream("PreviewData/Preview3D_PNG").read()
            self.assertTrue(preview.startswith(b"\x89PNG\r\n\x1a\n"))
        finally:
            ole.close()

    def test_a_flat_top_uses_the_sample_full_scale_code(self):
        grid = np.full((4, 6), 3.175, dtype=np.float32)
        blob = write_v3m(grid, width_mm=25.4, height_mm=12.7, depth_mm=3.175)
        ole = olefile.OleFileIO(io.BytesIO(blob))
        try:
            view = ole.openstream("ReliefData/ViewData").read()
        finally:
            ole.close()
        raw = __import__("zlib").decompress(view[4:])
        codes = np.frombuffer(raw, dtype="<u2", offset=8)
        self.assertTrue(np.all(codes == FULL_HEIGHT_CODE))

    def test_export_from_an_stl_has_the_expected_grid(self):
        relief = build_relief(plate(5.0, 20.0), width_mm=20, depth_mm=5, resolution=16, zero_mm=0)
        self.assertEqual((relief.nx, relief.ny), (16, 16))
        blob = write_v3m(relief.heights, relief.width_mm, relief.height_mm, relief.relief_z_mm)
        ole = olefile.OleFileIO(io.BytesIO(blob))
        try:
            nx, ny, width, height, _origin_x, _origin_y = parse_version_size(
                ole.openstream("VersionData/Version").read()
            )
            _zmin, zmax, grid = parse_view_data(ole.openstream("ReliefData/ViewData").read(), nx, ny)
        finally:
            ole.close()
        self.assertEqual((nx, ny), (16, 16))
        self.assertAlmostEqual(width, 20.0)
        self.assertAlmostEqual(height, 20.0)
        self.assertAlmostEqual(zmax, 5.0, places=4)
        self.assertTrue(np.allclose(grid, 5.0, atol=1e-4))


class AppFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_state()
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), AppHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        reset_state()

    def test_open_preview_and_export(self):
        page = urllib.request.urlopen(self._url("/")).read().decode("utf-8")
        self.assertIn("Export V3M", page)
        from app import PAGE

        self.assertTrue(PAGE.is_file())
        self.assertIn("millimetres", page)
        self.assertIn('id="bar"', page)
        self.assertIn("Tilt about X", page)
        self.assertIn("Tilt about Y", page)
        self.assertIn("Quarter turn about Z", page)

        raw = write_ascii_stl(plate(4.0, 10.0))
        request = urllib.request.Request(
            self._url("/api/open"),
            data=raw,
            headers={"X-Filename": "plate.stl"},
            method="POST",
        )
        opened_events = _events(urllib.request.urlopen(request))
        self.assertTrue(any(0 < event.get("progress", 0) < 1 for event in opened_events))
        self.assertLess(opened_events[0]["progress"], opened_events[-1]["progress"])
        opened = opened_events[-1]
        self.assertEqual(opened["nx"], 200)
        self.assertEqual(opened["ny"], 200)
        self.assertAlmostEqual(opened["relief_z_mm"], 4.0, places=3)

        body = json.dumps(
            {
                "face": "+Z",
                "turn": 0,
                "width_mm": 30,
                "height_mm": 10,
                "depth_mm": 6,
                "driver": "width",
                "resolution": 12,
                "zero_mm": 1,
                "natural": False,
            }
        ).encode("utf-8")
        preview_events = _events(
            urllib.request.urlopen(
                urllib.request.Request(
                    self._url("/api/preview"),
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
            )
        )
        self.assertTrue(any(0 < event.get("progress", 0) < 1 for event in preview_events))
        preview = preview_events[-1]
        self.assertEqual((preview["nx"], preview["ny"]), (12, 12))
        self.assertAlmostEqual(preview["width_mm"], 30.0)
        self.assertAlmostEqual(preview["height_mm"], 30.0)
        self.assertAlmostEqual(preview["relief_z_mm"], 5.0, places=3)

        exported_events = _events(
            urllib.request.urlopen(
                urllib.request.Request(
                    self._url("/api/export"),
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
            )
        )
        self.assertTrue(any(0 < event.get("progress", 0) < 1 for event in exported_events))
        steps = {event.get("step") for event in exported_events}
        self.assertIn("Building relief", steps)
        self.assertIn("Writing V3M", steps)
        exported = exported_events[-1]
        self.assertEqual(exported["filename"], "plate.v3m")
        blob = base64.b64decode(exported["file_b64"])
        ole = olefile.OleFileIO(io.BytesIO(blob))
        try:
            nx, ny, width, height, _origin_x, _origin_y = parse_version_size(
                ole.openstream("VersionData/Version").read()
            )
            _zmin, zmax, grid = parse_view_data(ole.openstream("ReliefData/ViewData").read(), nx, ny)
        finally:
            ole.close()
        self.assertEqual((nx, ny), (12, 12))
        self.assertAlmostEqual(width, 30.0)
        self.assertAlmostEqual(height, 30.0)
        self.assertAlmostEqual(zmax, 5.0, places=3)
        self.assertTrue(np.allclose(grid, 5.0, atol=1e-3))

    def test_tilt_changes_preview_and_export(self):
        raw = write_ascii_stl(plate(4.0, 10.0))
        urllib.request.urlopen(
            urllib.request.Request(
                self._url("/api/open"),
                data=raw,
                headers={"X-Filename": "plate.stl"},
                method="POST",
            )
        ).read()
        body = json.dumps(
            {
                "face": "+Z",
                "turn": 0,
                "tilt_x": 0,
                "tilt_y": 90,
                "driver": "width",
                "resolution": 16,
                "natural": True,
            }
        ).encode("utf-8")
        preview = _events(
            urllib.request.urlopen(
                urllib.request.Request(
                    self._url("/api/preview"),
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
            )
        )[-1]
        self.assertAlmostEqual(preview["natural_x"], 4.0, places=4)
        self.assertAlmostEqual(preview["natural_z"], 10.0, places=4)
        self.assertAlmostEqual(preview["relief_z_mm"], 10.0, places=3)
        self.assertEqual(preview["tilt_y"], 90)
        exported = _events(
            urllib.request.urlopen(
                urllib.request.Request(
                    self._url("/api/export"),
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
            )
        )[-1]
        ole = olefile.OleFileIO(io.BytesIO(base64.b64decode(exported["file_b64"])))
        try:
            nx, ny, _width, _height, _ox, _oy = parse_version_size(ole.openstream("VersionData/Version").read())
            _zmin, zmax, grid = parse_view_data(ole.openstream("ReliefData/ViewData").read(), nx, ny)
        finally:
            ole.close()
        self.assertAlmostEqual(zmax, 10.0, places=3)
        self.assertGreater(float(grid.max()), 9.0)
        self.assertLess(float(grid.min()), 1.0)

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"


def _events(response) -> list:
    body = response.read().decode("utf-8")
    return [json.loads(line) for line in body.splitlines() if line.strip()]


if __name__ == "__main__":
    unittest.main()
