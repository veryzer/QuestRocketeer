"""Write a Vectric V3M relief as an OLE compound file.

What a real file does
----------------------
Filext's survey of ``.v3m`` files says about 95% are Microsoft compound files
(MS-CFB). They start with ``D0 CF 11 E0 A1 B1 1A E1`` and contain sections
named ReliefData, VectorData, VersionData and PreviewData. The clipart browser
shows the file from that container plus ``PreviewData/Preview3D_PNG``. It does
not need a height grid to list the file.

A public Aspire job (Vectric's "Sweet Dreams" project, a ``.crv3d``, the same
kind of container) stores each component's heights in ``ModelObjects/ObjectData``,
in an object whose name is the ASCII string ``rlfModelRelief``. There is no
stream called ``Relief``. The bytes after that name in Vectric's own file are
a proprietary block: a short header whose type field is 5, then the four bytes
``38 96 fc 8a``, then a payload whose bytes are uniformly spread across all
256 values. zlib, zstd, brotli and lz4 do not decode it, and two payloads
XORed together stay uniform, so it is not a repeating mask. PowerWhittle's
public notes call ``.v3m`` / ``.3dclip`` height data encrypted. This writer
does not invent a cipher and does not copy that block.

An earlier writer put a plain float grid in ``ReliefData/Relief`` only. VCarve
listed the file and drew the preview image, then imported a component with no
heights, because it never read that stream.

What this writer stores
------------------------
Heights are millimetres. There is no division by 25.4. The same grid is written
three times so a reader can find it under the name it already uses:

* ``ModelObjects/ObjectData`` and ``ReliefData/rlfModelRelief`` — the object
  below. Both streams are the same bytes.
* ``ReliefData/Relief`` — the plain header plus float32 grid, kept so the grid
  can be read back without the object wrapper.

``rlfModelRelief`` object, little-endian, after a 14-byte lead-in copied from
the public job (``04 00 00 00 01 01 00 00 00 01 00 00 00 00``) and a ``uint32``
length plus the ASCII name ``rlfModelRelief``:

======  ===========  =====================================================
Offset  Type         Meaning
======  ===========  =====================================================
0       uint32       0
4       uint32       grid size in bytes, ``nx * ny * 4``
8       uint32       0, uncompressed float32 (Vectric's own files use 5)
12      uint32       cell count in X
16      uint32       cell count in Y
20      float64      width, X size in mm
28      float64      height, Y size in mm
36      float64      depth, tallest cell in mm
44      float32 × N  heights, row-major, ``index = y * nx + x``
44+4N   uint8 × N    255 for every cell (opaque)
======  ===========  =====================================================

Row 0 is the minimum Y edge and column 0 is the minimum X edge. A cell is the
maximum mesh Z above the zero plane, in millimetres. A cell the mesh does not
cover is 0. Every cell is marked opaque: a Vectric relief with no opaque pixels
draws nothing.

``VectorData/MaterialSize`` is the prefix from the public job: ``uint32 8``,
bytes ``00 01``, then six float64 bounds. Z runs from ``-depth`` up to 0, which
is the modelling plane in that job (top of the stock at 0). X and Y run from 0
to the relief size. The numbers are millimetres; the public sample stored
inches only because that job was set up in inches. There is no units flag.

``VersionData/Version`` is ``uint32 1`` then ``uint32 1`` (millimetres). It is
not Vectric's license record.

``PreviewData/Preview3D_PNG`` is a greyscale PNG of this grid, white at the
tallest cell, longest side at most 256. That is the clipart thumbnail.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

RELIEF_VERSION = 1
UNITS_MILLIMETRES = 1
RELIEF_HEADER = struct.Struct("<III3d")
# u32 0, nbytes, codec 0, nx, ny, then three float64 sizes.
OBJECT_HEADER = struct.Struct("<5I3d")
RELIEF_NAME = b"rlfModelRelief"
# Bytes immediately before the name in the public Aspire job.
OBJECT_LEAD = bytes.fromhex("0400000001010000000100000000")
assert RELIEF_HEADER.size == 36
assert OBJECT_HEADER.size == 44
assert len(OBJECT_LEAD) == 14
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
    _tick(progress, 0.0)
    width, height, depth = float(width_mm), float(height_mm), float(depth_mm)
    relief = RELIEF_HEADER.pack(RELIEF_VERSION, nx, ny, width, height, depth) + heights.tobytes()
    model = _model_object(heights, width, height, depth)
    # Top of the stock at Z = 0, thickness running downward, as in the public job.
    material = struct.pack("<IBB6d", 8, 0, 1, 0.0, 0.0, -depth, width, height, 0.0)
    version = struct.pack("<II", RELIEF_VERSION, UNITS_MILLIMETRES)
    _tick(progress, 0.15)
    preview = _preview_png(heights, progress)
    _tick(progress, 0.85)
    blob = _compound_file(
        {
            "Relief": relief,
            "rlfModelRelief": model,
            "MaterialSize": material,
            "Version": version,
            "Preview3D_PNG": preview,
            "ObjectData": model,
        },
        progress,
    )
    _tick(progress, 1.0)
    return blob


def _model_object(heights: np.ndarray, width: float, height: float, depth: float) -> bytes:
    ny, nx = heights.shape
    grid = heights.tobytes()
    header = OBJECT_HEADER.pack(0, len(grid), 0, nx, ny, width, height, depth)
    mask = bytes([255]) * (nx * ny)
    return OBJECT_LEAD + struct.pack("<I", len(RELIEF_NAME)) + RELIEF_NAME + header + grid + mask


def parse_relief_stream(data: bytes) -> tuple[int, int, float, float, float, np.ndarray]:
    """Read ``ReliefData/Relief``. Returns nx, ny, width, height, depth, grid."""
    if len(data) < RELIEF_HEADER.size:
        raise ValueError("Relief stream is shorter than its header.")
    version, nx, ny, width, height, depth = RELIEF_HEADER.unpack_from(data, 0)
    if version != RELIEF_VERSION:
        raise ValueError(f"Unsupported relief version {version}.")
    count = nx * ny
    need = RELIEF_HEADER.size + count * 4
    if len(data) < need:
        raise ValueError("Relief stream is shorter than its grid.")
    grid = np.frombuffer(data, dtype="<f4", count=count, offset=RELIEF_HEADER.size)
    return nx, ny, width, height, depth, grid.reshape(ny, nx).copy()


def parse_model_relief(data: bytes) -> tuple[int, int, float, float, float, np.ndarray]:
    """Read an ``rlfModelRelief`` object. Returns nx, ny, width, height, depth, grid."""
    at = data.find(RELIEF_NAME)
    if at < 0 or at < 4:
        raise ValueError("No rlfModelRelief object.")
    name_len = struct.unpack_from("<I", data, at - 4)[0]
    if name_len != len(RELIEF_NAME):
        raise ValueError("rlfModelRelief name length does not match.")
    start = at + len(RELIEF_NAME)
    if len(data) < start + OBJECT_HEADER.size:
        raise ValueError("rlfModelRelief object is shorter than its header.")
    _zero, nbytes, codec, nx, ny, width, height, depth = OBJECT_HEADER.unpack_from(data, start)
    if codec != 0:
        raise ValueError(f"Unsupported relief codec {codec}.")
    count = nx * ny
    if nbytes != count * 4:
        raise ValueError("rlfModelRelief grid size does not match its dimensions.")
    grid_at = start + OBJECT_HEADER.size
    need = grid_at + count * 4 + count
    if len(data) < need:
        raise ValueError("rlfModelRelief object is shorter than its grid.")
    grid = np.frombuffer(data, dtype="<f4", count=count, offset=grid_at)
    mask = data[grid_at + count * 4 : grid_at + count * 5]
    if mask != bytes([255]) * count:
        raise ValueError("rlfModelRelief has a pixel that is not opaque.")
    return nx, ny, width, height, depth, grid.reshape(ny, nx).copy()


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
    n_dir = (12 * 128 + _SECTOR - 1) // _SECTOR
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
    VersionData (11), ModelObjects (12). PreviewData is the sibling root.
    ReliefData's streams: Relief (6) then rlfModelRelief (14).
    """
    black = 1

    def locate(name: str) -> tuple[int, int]:
        payload = streams[name]
        if name in small:
            return mini_start[name], len(payload)
        return big_ids[name][0], len(payload)

    relief_at, relief_size = locate("Relief")
    object_at, object_size = locate("rlfModelRelief")
    material_at, material_size = locate("MaterialSize")
    preview_at, preview_size = locate("Preview3D_PNG")
    version_at, version_size = locate("Version")
    data_at, data_size = locate("ObjectData")
    root_start = mini_ids[0] if mini_ids else _ENDOFCHAIN
    root_size = mini_stream_size

    # Sid: 0 root, 1 ReliefData, 2 VectorData, 3 PreviewData, 4 VersionData,
    # 5 ModelObjects, 6 Relief, 7 rlfModelRelief, 8 MaterialSize,
    # 9 Preview3D_PNG, 10 Version, 11 ObjectData.
    entries = [
        _entry("Root Entry", 5, black, _NOSTREAM, _NOSTREAM, 3, root_start, root_size),
        _entry("ReliefData", 1, black, _NOSTREAM, _NOSTREAM, 6, 0, 0),
        _entry("VectorData", 1, black, 1, _NOSTREAM, 8, 0, 0),
        _entry("PreviewData", 1, black, 2, 4, 9, 0, 0),
        _entry("VersionData", 1, black, _NOSTREAM, 5, 10, 0, 0),
        _entry("ModelObjects", 1, black, _NOSTREAM, _NOSTREAM, 11, 0, 0),
        _entry("Relief", 2, black, _NOSTREAM, 7, _NOSTREAM, relief_at, relief_size),
        _entry("rlfModelRelief", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, object_at, object_size),
        _entry("MaterialSize", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, material_at, material_size),
        _entry("Preview3D_PNG", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, preview_at, preview_size),
        _entry("Version", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, version_at, version_size),
        _entry("ObjectData", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, data_at, data_size),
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
