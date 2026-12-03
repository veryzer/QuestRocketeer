"""Read binary and ASCII STL into a triangle soup. Coordinates are left as stored."""

from __future__ import annotations

import struct

import numpy as np


class StlError(ValueError):
    """The bytes are not a usable STL mesh."""


def load_stl(data: bytes, progress=None) -> np.ndarray:
    """Return triangles as a float64 array of shape (n, 3, 3).

    ``progress(fraction)`` runs from 0 to 1 while the triangles are read.
    """
    if not data or not data.strip():
        raise StlError("The file is empty.")
    if progress is not None:
        progress(0.0)
    if _looks_binary(data):
        tris = _load_binary(data, progress)
    else:
        tris = _load_ascii(data, progress)
    if tris.shape[0] == 0:
        raise StlError("This STL has no triangles.")
    if not np.isfinite(tris).all():
        raise StlError("This STL has a vertex that is not a finite number.")
    return tris


def _looks_binary(data: bytes) -> bool:
    """Binary STL is 84 bytes plus 50 bytes per triangle.

    A binary header may start with the letters "solid", so the length is the
    reliable check. ASCII is used when the length does not match and the text
    contains facets.
    """
    if len(data) < 84:
        return False
    count = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + count * 50
    if expected == len(data) and count > 0:
        return True
    head = data.lstrip()[:5].lower()
    if head == b"solid" and b"facet" in data.lower():
        return False
    return expected <= len(data) and count > 0 and head != b"solid"


def _load_binary(data: bytes, progress=None) -> np.ndarray:
    count = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + count * 50
    if len(data) < expected:
        raise StlError("This binary STL is shorter than its triangle count.")
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertex", "<f4", (3, 3)), ("attr", "<u2")])
    chunks = []
    step = 8192
    for start in range(0, count, step):
        take = min(step, count - start)
        records = np.frombuffer(data, dtype=dtype, count=take, offset=84 + start * 50)
        chunks.append(np.array(records["vertex"], dtype=np.float64, copy=True))
        if progress is not None:
            progress((start + take) / count)
    if not chunks:
        return np.zeros((0, 3, 3), dtype=np.float64)
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)


def _load_ascii(data: bytes, progress=None) -> np.ndarray:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    triangles: list[list[tuple[float, float, float]]] = []
    current: list[tuple[float, float, float]] = []
    lines = text.splitlines()
    total = max(1, len(lines))
    for index, line in enumerate(lines):
        parts = line.split()
        if len(parts) >= 4 and parts[0].lower() == "vertex":
            try:
                current.append((float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError as exc:
                raise StlError("This ASCII STL has a vertex that is not a number.") from exc
            if len(current) == 3:
                triangles.append(current)
                current = []
        if progress is not None and (index == total - 1 or index % 400 == 0):
            progress((index + 1) / total)
    if not triangles:
        raise StlError("No triangles found. The file is not an ASCII or binary STL.")
    return np.asarray(triangles, dtype=np.float64)
