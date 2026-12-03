"""Write a Vectric V3M relief as an OLE compound file.

The layout comes from ``Rectangular_0.5.v3m``, a clipart file VCarve reads.
That file is an OLE compound document with four streams:

* ``ReliefData/ViewData`` holds the heights.
* ``VectorData/Boundary`` holds the outline as ``vdLineSpan`` records.
* ``VersionData/Version`` holds the name and the pixel and millimetre size.
* ``PreviewData/Preview3D_PNG`` is the clipart thumbnail.

``ViewData`` is a little-endian ``uint32`` byte count, then a zlib stream
(header ``78 9c``). Inflated, the payload is:

======  ===========  =====================================================
Offset  Type         Meaning
======  ===========  =====================================================
0       float32      minimum height, 0 in the sample
4       float32      maximum height, in millimetres
8       uint16 × N   height codes, row-major, ``index = y * nx + x``
======  ===========  =====================================================

``N = nx * ny``. In the sample the grid is 2000 by 2000 and lives in a 30 mm
square, with the 1 inch by 0.5 inch rectangle centred in it. Code 0 is the
empty ground. The only other code is ``0xFDE9`` (65001), and it fills the
rectangle. The header maximum is that rectangle's height, about 3.175 mm.
This writer maps 0 to the minimum and 65001 to the maximum, linearly.

Row 0 is the minimum Y edge and column 0 is the minimum X edge. Lengths are
millimetres. The outline is centred on the origin, as in the sample.
"""

from __future__ import annotations

import struct
import uuid
import zlib

import numpy as np

# The only non-zero height code in Rectangular_0.5.v3m. It fills the rectangle
# and corresponds to the float32 maximum stored in front of the grid.
FULL_HEIGHT_CODE = 65001
assert struct.calcsize("<64sHBBIII16sIQQIII") == 128
assert struct.calcsize("<8s16sHHHHHHLLLLLLLLLL") + 109 * 4 == 512

# MS-CFB constants.
_ENDOFCHAIN = 0xFFFFFFFE
_FREESECT = 0xFFFFFFFF
_FATSECT = 0xFFFFFFFD
_NOSTREAM = 0xFFFFFFFF
_CUTOFF = 4096
_SECTOR = 512
_MINI = 64


def write_v3m(
    relief_heights: np.ndarray,
    width_mm: float,
    height_mm: float,
    depth_mm: float,
    progress=None,
) -> bytes:
    """Pack a height grid into a V3M compound file. Sizes are millimetres.

    ``progress(fraction)`` is called with values from 0 to 1 while the file is
    packed, including while the preview image is built.
    """
    heights = np.ascontiguousarray(relief_heights, dtype="<f4")
    if heights.ndim != 2 or heights.size == 0:
        raise ValueError("The relief grid is empty.")
    ny, nx = heights.shape
    if not np.isfinite(heights).all():
        raise ValueError("The relief grid has a non-finite height.")
    if depth_mm < 0:
        raise ValueError("Depth is negative.")
    _tick(progress, 0.0)
    width, height = float(width_mm), float(height_mm)
    view = _view_data(heights)
    version = _version_stream(nx, ny, width, height)
    boundary = _boundary(width, height)
    _tick(progress, 0.15)
    preview = _preview_png(heights, progress)
    _tick(progress, 0.85)
    blob = _compound_file(
        {
            "ViewData": view,
            "Boundary": boundary,
            "Version": version,
            "Preview3D_PNG": preview,
        },
        progress,
    )
    _tick(progress, 1.0)
    return blob


def _view_data(heights: np.ndarray) -> bytes:
    """zlib height block, prefixed by the compressed size, as in the sample."""
    zmin = np.float32(0.0)
    zmax = np.float32(heights.max())
    if not np.isfinite(zmax) or zmax <= 0:
        codes = np.zeros(heights.shape, dtype="<u2")
        zmax = np.float32(0.0)
    else:
        scaled = np.rint(heights.astype(np.float64) / float(zmax) * FULL_HEIGHT_CODE)
        codes = np.clip(scaled, 0, FULL_HEIGHT_CODE).astype("<u2")
    raw = struct.pack("<ff", float(zmin), float(zmax)) + np.ascontiguousarray(codes).tobytes()
    compressed = zlib.compress(raw)
    return struct.pack("<I", len(compressed)) + compressed


def _version_stream(nx: int, ny: int, width: float, height: float) -> bytes:
    """Name, pixel size and millimetre size, in the sample's record order.

    The product string is ``Aspire`` because that is what ``Rectangular_0.5.v3m``
    carries. The ``uint32`` pair 8, 18 and the leading ``0x41`` are the bytes
    that sit in that file around the size fields.
    """
    origin_x = -width / 2.0
    origin_y = -height / 2.0
    return b"".join(
        (
            struct.pack("<I", 1),
            _utf16("Aspire"),
            struct.pack("<II", 8, 18),
            _utf16("relief"),
            _utf16("stl-to-v3m"),
            bytes((0x41,)),
            struct.pack("<IIIIII", 1, 2, 0, nx, ny, 0),
            struct.pack("<fffff", width, height, origin_x, origin_y, 0.0),
        )
    )


def _utf16(text: str) -> bytes:
    if len(text) > 255:
        raise ValueError("V3M text is longer than 255 characters.")
    return b"\xff\xfe\xff" + bytes((len(text),)) + text.encode("utf-16-le")


def _boundary(width: float, height: float) -> bytes:
    """A closed rectangle centred on the origin, in the sample's span layout."""
    x0, x1 = -width / 2.0, width / 2.0
    y0, y1 = -height / 2.0, height / 2.0
    corners = ((x0, y1), (x0, y0), (x1, y0), (x1, y1))
    spans = []
    for index, (x_start, y_start) in enumerate(corners):
        x_end, y_end = corners[(index + 1) % 4]
        spans.append(_line_span(x_start, y_start, x_end, y_end, last=index == 3))
    return b"".join(
        (
            struct.pack("<I", 1),
            _class("vdContourGroup"),
            struct.pack("<II", 2, 1),
            _class("vdContour"),
            struct.pack("<Ii", 2, -1),
            struct.pack("<dd", 0.001, 0.0),
            struct.pack("<HI", 0, 4),
            _class("vdLineSpan"),
            b"".join(spans),
        )
    )


def _class(name: str) -> bytes:
    raw = name.encode("ascii")
    return b"\xff\xff\x01\x00" + struct.pack("<H", len(raw)) + raw


def _line_span(x0: float, y0: float, x1: float, y1: float, last: bool) -> bytes:
    body = struct.pack("<II", 2, 1) + struct.pack("<dddddd", x0, y0, 0.0, x1, y1, 0.0) + struct.pack("<I", 1)
    if last:
        return body + uuid.uuid4().bytes_le + b"\x01"
    return body + struct.pack("<H", 0x8005)


def parse_view_data(data: bytes, nx: int, ny: int) -> tuple[float, float, np.ndarray]:
    """Inflate ``ReliefData/ViewData``. Returns zmin, zmax, and heights in mm."""
    if len(data) < 8:
        raise ValueError("ViewData is too short.")
    size = struct.unpack_from("<I", data, 0)[0]
    if size != len(data) - 4:
        raise ValueError("ViewData size does not match its zlib block.")
    raw = zlib.decompress(data[4:])
    count = nx * ny
    need = 8 + count * 2
    if len(raw) != need:
        raise ValueError("Inflated ViewData does not match the pixel size.")
    zmin, zmax = struct.unpack_from("<ff", raw, 0)
    codes = np.frombuffer(raw, dtype="<u2", count=count, offset=8).astype(np.float64)
    if zmax <= 0:
        heights = np.zeros((ny, nx), dtype=np.float32)
    else:
        heights = (codes / FULL_HEIGHT_CODE * zmax).astype(np.float32).reshape(ny, nx)
    return float(zmin), float(zmax), heights


def parse_version_size(data: bytes) -> tuple[int, int, float, float, float, float]:
    """Read nx, ny, width, height, origin x and origin y from ``Version``."""
    # The size record is the 0x41 that introduces the pixel counts, after the text.
    for at in range(len(data) - 45, -1, -1):
        if data[at] != 0x41:
            continue
        _one, _two, _zero, nx, ny, _pad = struct.unpack_from("<IIIIII", data, at + 1)
        if nx < 1 or ny < 1 or nx > 10000 or ny > 10000:
            continue
        width, height, origin_x, origin_y, _end = struct.unpack_from("<fffff", data, at + 25)
        return int(nx), int(ny), float(width), float(height), float(origin_x), float(origin_y)
    raise ValueError("Version stream has no pixel size.")


def _tick(progress, fraction: float) -> None:
    if progress is not None:
        progress(float(fraction))


def _preview_png(heights: np.ndarray, progress=None) -> bytes:
    """Greyscale PNG of the grid. White is the tallest cell. Longest side ≤ 256."""
    ny, nx = heights.shape
    longest = max(nx, ny, 1)
    scale = min(1.0, 256 / longest)
    tw, th = max(1, int(round(nx * scale))), max(1, int(round(ny * scale)))
    if tw == nx and th == ny:
        sample = heights
    else:
        xs = np.linspace(0, nx - 1, tw).astype(int)
        ys = np.linspace(0, ny - 1, th).astype(int)
        sample = heights[np.ix_(ys, xs)]
    peak = float(sample.max()) if sample.size else 0.0
    if peak <= 0:
        gray = np.zeros((th, tw), dtype=np.uint8)
    else:
        gray = np.clip(np.round(sample / peak * 255.0), 0, 255).astype(np.uint8)
    return _png_gray(gray, progress)


def _png_gray(pixels: np.ndarray, progress=None) -> bytes:
    height, width = pixels.shape

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    rows = []
    for y in range(height):
        rows.append(b"\x00" + pixels[y].tobytes())
        if progress is not None and (y == height - 1 or y % 16 == 0):
            progress(0.15 + 0.65 * (y + 1) / height)
    raw = b"".join(rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _compound_file(streams: dict[str, bytes], progress=None) -> bytes:
    """MS-CFB with the V3M sections. Small streams sit in the mini stream."""
    small: dict[str, bytes] = {}
    big: dict[str, bytes] = {}
    for name, payload in streams.items():
        (small if len(payload) < _CUTOFF else big)[name] = payload

    mini_sectors: list[bytes] = []
    mini_start: dict[str, int] = {}
    for name, payload in small.items():
        mini_start[name] = len(mini_sectors)
        padded = payload + bytes((-len(payload)) % _MINI)
        mini_sectors.extend(padded[i : i + _MINI] for i in range(0, len(padded), _MINI))

    def sectors_of(payload: bytes) -> list[bytes]:
        if not payload:
            return []
        padded = payload + bytes((-len(payload)) % _SECTOR)
        return [padded[i : i + _SECTOR] for i in range(0, len(padded), _SECTOR)]

    mini_blob = b"".join(mini_sectors)
    mini_data = sectors_of(mini_blob) if mini_sectors else []
    big_data = {name: sectors_of(payload) for name, payload in big.items()}
    n_minifat = (len(mini_sectors) + 127) // 128 if mini_sectors else 0
    # 12 directory entries: root, five storages, six streams.
    n_dir = (9 * 128 + _SECTOR - 1) // _SECTOR
    rest = n_minifat + n_dir + len(mini_data) + sum(len(parts) for parts in big_data.values())
    n_fat = 1
    while (n_fat + rest + 127) // 128 > n_fat:
        n_fat += 1
    n_sectors = n_fat + rest

    cursor = 0

    def take(count: int) -> list[int]:
        nonlocal cursor
        ids = list(range(cursor, cursor + count))
        cursor += count
        return ids

    fat_ids = take(n_fat)
    minifat_ids = take(n_minifat)
    dir_ids = take(n_dir)
    mini_ids = take(len(mini_data))
    big_ids = {name: take(len(parts)) for name, parts in big_data.items()}
    if cursor != n_sectors:
        raise RuntimeError("Compound-file sector count does not add up.")

    fat = [_FREESECT] * (n_fat * 128)
    for sector in fat_ids:
        fat[sector] = _FATSECT

    def link(chain: list[int]) -> None:
        for left, right in zip(chain, chain[1:]):
            fat[left] = right
        if chain:
            fat[chain[-1]] = _ENDOFCHAIN

    link(minifat_ids)
    link(dir_ids)
    link(mini_ids)
    for chain in big_ids.values():
        link(chain)

    mini_fat = [_FREESECT] * (n_minifat * 128)
    for name, payload in small.items():
        start = mini_start[name]
        count = max(1, (len(payload) + _MINI - 1) // _MINI) if payload else 0
        for offset in range(count - 1):
            mini_fat[start + offset] = start + offset + 1
        if count:
            mini_fat[start + count - 1] = _ENDOFCHAIN

    directory = _directory(
        streams,
        small,
        big,
        mini_start,
        big_ids,
        mini_ids,
        len(mini_sectors) * _MINI,
    )
    if len(directory) != n_dir * _SECTOR:
        raise RuntimeError("Directory is not a whole number of sectors.")

    parts = [b"\x00" * _SECTOR for _ in range(n_sectors)]
    written = 0
    total = max(1, n_sectors)

    def place(sector: int, payload: bytes) -> None:
        nonlocal written
        parts[sector] = payload
        written += 1
        if progress is not None and (written == total or written % 8 == 0):
            progress(0.85 + 0.14 * written / total)

    for index, sector in enumerate(fat_ids):
        chunk = fat[index * 128 : (index + 1) * 128]
        place(sector, struct.pack("<128I", *chunk))
    for index, sector in enumerate(minifat_ids):
        chunk = mini_fat[index * 128 : (index + 1) * 128]
        place(sector, struct.pack("<128I", *chunk))
    for index, sector in enumerate(dir_ids):
        place(sector, directory[index * _SECTOR : (index + 1) * _SECTOR])
    for index, sector in enumerate(mini_ids):
        place(sector, mini_data[index])
    for name, chain in big_ids.items():
        for index, sector in enumerate(chain):
            place(sector, big_data[name][index])

    header = _header(
        n_fat=n_fat,
        fat_ids=fat_ids,
        first_dir=dir_ids[0],
        first_minifat=minifat_ids[0] if minifat_ids else _ENDOFCHAIN,
        n_minifat=n_minifat,
    )
    return header + b"".join(parts)


def _header(
    *,
    n_fat: int,
    fat_ids: list[int],
    first_dir: int,
    first_minifat: int,
    n_minifat: int,
) -> bytes:
    difat = [_FREESECT] * 109
    for index, sector in enumerate(fat_ids):
        difat[index] = sector
    prefix = struct.pack(
        "<8s16sHHHHHHLLLLLLLLLL",
        bytes.fromhex("D0CF11E0A1B11AE1"),
        bytes(16),
        0x003E,  # minor version
        3,  # 512-byte sectors
        0xFFFE,
        9,
        6,
        0,
        0,
        0,  # directory-sector count is 0 in version 3
        n_fat,
        first_dir,
        0,
        _CUTOFF,
        first_minifat,
        n_minifat,
        _ENDOFCHAIN,
        0,
    )
    return prefix + struct.pack("<109I", *difat)


def _directory(
    streams: dict[str, bytes],
    small: dict[str, bytes],
    big: dict[str, bytes],
    mini_start: dict[str, int],
    big_ids: dict[str, list[int]],
    mini_ids: list[int],
    mini_stream_size: int,
) -> bytes:
    """Storages in MS-CFB order: UTF-16 length first, then uppercase code unit.

    Lengths include the terminating null. Every node is black. The clipart
    browser already opened an all-black tree, so the same colouring is kept.

    Root children, in order: ReliefData (10), VectorData (10), PreviewData (11),
    VersionData (11). PreviewData is the sibling root. Each storage has one stream:
    ViewData, Boundary, Preview3D_PNG, Version.
    """
    black = 1

    def locate(name: str) -> tuple[int, int]:
        payload = streams[name]
        if name in small:
            return mini_start[name], len(payload)
        return big_ids[name][0], len(payload)

    view_at, view_size = locate("ViewData")
    boundary_at, boundary_size = locate("Boundary")
    preview_at, preview_size = locate("Preview3D_PNG")
    version_at, version_size = locate("Version")
    root_start = mini_ids[0] if mini_ids else _ENDOFCHAIN
    root_size = mini_stream_size

    # Sid: 0 root, 1 ReliefData, 2 VectorData, 3 PreviewData, 4 VersionData,
    # 5 ViewData, 6 Boundary, 7 Preview3D_PNG, 8 Version.
    entries = [
        _entry("Root Entry", 5, black, _NOSTREAM, _NOSTREAM, 3, root_start, root_size),
        _entry("ReliefData", 1, black, _NOSTREAM, _NOSTREAM, 5, 0, 0),
        _entry("VectorData", 1, black, 1, _NOSTREAM, 6, 0, 0),
        _entry("PreviewData", 1, black, 2, 4, 7, 0, 0),
        _entry("VersionData", 1, black, _NOSTREAM, _NOSTREAM, 8, 0, 0),
        _entry("ViewData", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, view_at, view_size),
        _entry("Boundary", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, boundary_at, boundary_size),
        _entry("Preview3D_PNG", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, preview_at, preview_size),
        _entry("Version", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, version_at, version_size),
    ]
    raw = b"".join(entries)
    return raw + bytes((-len(raw)) % _SECTOR)


def _entry(
    name: str,
    kind: int,
    color: int,
    left: int,
    right: int,
    child: int,
    start: int,
    size: int,
) -> bytes:
    encoded = name.encode("utf-16-le")
    name_bytes = encoded + b"\x00\x00"
    if len(name_bytes) > 64:
        raise ValueError(f"Compound-file name is too long: {name}")
    return struct.pack(
        "<64sHBBIII16sIQQIII",
        name_bytes.ljust(64, b"\x00"),
        len(name_bytes),
        kind,
        color,
        left,
        right,
        child,
        bytes(16),
        0,
        0,
        0,
        start,
        size,
        0,
    )
