"""Write a Vectric V3M relief as an OLE compound file.

What is known from public sources
---------------------------------
Filext's survey of real ``.v3m`` files, and the TrID signature, say that about
95% of them are Microsoft compound files (MS-CFB): the first eight bytes are
``D0 CF 11 E0 A1 B1 1A E1``, and the file contains sections named ReliefData,
VectorData, VersionData and PreviewData. Vectric's own help says a V3M imported
into Aspire or VCarve becomes one component, at the size stored in the file.

The same public reverse-engineering notes (PowerWhittle ``re/SPEC.md``, from
Aspire trial ``.crv3d`` jobs, which are the same kind of compound file) describe
sibling streams this writer reuses by name:

* ``VersionData/Version``
* ``VectorData/MaterialSize`` — observed layout ``u32 8``, two zero bytes, then
  six little-endian float64 bounds: x min, y min, z min, x max, y max, z max
* ``PreviewData/Preview3D_PNG``

Those notes also say the ``.v3m`` byte layout itself is still an open question,
and that commercial ``.v3m`` / ``.3dclip`` height payloads they inspected were
high-entropy (compressed or encrypted). Nothing published confirms that VCarve
will accept the plain height grid below. This writer does not encrypt it.

Assumed relief stream (``ReliefData/Relief``)
----------------------------------------------
Little-endian, units millimetres. There is no inch conversion.

======  ===========  =====================================================
Offset  Type         Meaning
======  ===========  =====================================================
0       uint32       version, always 1
4       uint32       cell count in X (columns)
8       uint32       cell count in Y (rows)
12      float64      width, X size in mm
20      float64      height, Y size in mm
28      float64      depth, tallest cell in mm
36      float32 × N  heights, row-major, ``index = y * nx + x``
======  ===========  =====================================================

Row 0 is the minimum Y edge and column 0 is the minimum X edge. A cell is the
maximum mesh Z above the zero plane, in millimetres. A cell the mesh does not
cover is 0, the base. ``N = nx * ny``.

``VersionData/Version`` is ``uint32 1`` (record version) then ``uint32 1``
(units code: 1 means millimetres).

``MaterialSize`` uses the observed CRV3D prefix and stores the relief from
``(0, 0, 0)`` to ``(width, height, depth)`` millimetres, base at Z = 0.
Aspire *jobs* have been seen with Z max at 0 and Z min at minus the thickness.
A component file may not use that convention; see the README.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

RELIEF_VERSION = 1
UNITS_MILLIMETRES = 1
RELIEF_HEADER = struct.Struct("<III3d")
assert RELIEF_HEADER.size == 36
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


def write_v3m(relief_heights: np.ndarray, width_mm: float, height_mm: float, depth_mm: float) -> bytes:
    """Pack a height grid into a V3M compound file. Sizes are millimetres."""
    heights = np.ascontiguousarray(relief_heights, dtype="<f4")
    if heights.ndim != 2 or heights.size == 0:
        raise ValueError("The relief grid is empty.")
    ny, nx = heights.shape
    if not np.isfinite(heights).all():
        raise ValueError("The relief grid has a non-finite height.")
    header = RELIEF_HEADER.pack(RELIEF_VERSION, nx, ny, float(width_mm), float(height_mm), float(depth_mm))
    relief = header + heights.tobytes()
    material = struct.pack(
        "<IBB6d",
        8,
        0,
        0,
        0.0,
        0.0,
        0.0,
        float(width_mm),
        float(height_mm),
        float(depth_mm),
    )
    version = struct.pack("<II", RELIEF_VERSION, UNITS_MILLIMETRES)
    preview = _preview_png(heights)
    return _compound_file(
        {
            "Relief": relief,
            "MaterialSize": material,
            "Version": version,
            "Preview3D_PNG": preview,
        }
    )


def parse_relief_stream(data: bytes) -> tuple[int, int, float, float, float, np.ndarray]:
    """Read the assumed relief stream. Returns nx, ny, width, height, depth, grid."""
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


def _preview_png(heights: np.ndarray) -> bytes:
    """A small greyscale PNG so the preview section is a real image."""
    ny, nx = heights.shape
    longest = max(nx, ny, 1)
    scale = min(1.0, 64 / longest)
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
    return _png_gray(gray)


def _png_gray(pixels: np.ndarray) -> bytes:
    height, width = pixels.shape

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw = b"".join(b"\x00" + pixels[y].tobytes() for y in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _compound_file(streams: dict[str, bytes]) -> bytes:
    """MS-CFB with the four V3M sections. Small streams sit in the mini stream."""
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
    n_dir = 3  # 9 directory entries, padded to a whole number of sectors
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
    for index, sector in enumerate(fat_ids):
        chunk = fat[index * 128 : (index + 1) * 128]
        parts[sector] = struct.pack("<128I", *chunk)
    for index, sector in enumerate(minifat_ids):
        chunk = mini_fat[index * 128 : (index + 1) * 128]
        parts[sector] = struct.pack("<128I", *chunk)
    for index, sector in enumerate(dir_ids):
        parts[sector] = directory[index * _SECTOR : (index + 1) * _SECTOR]
    for index, sector in enumerate(mini_ids):
        parts[sector] = mini_data[index]
    for name, chain in big_ids.items():
        for index, sector in enumerate(chain):
            parts[sector] = big_data[name][index]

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
    """Four storages in shortlex order, each with one stream.

    MS-CFB orders sibling names by UTF-16 length first, then by uppercase
    code unit. With the terminating null included in that length:

    ReliefData (10) < VectorData (10) < PreviewData (11) < VersionData (11)

    VectorData is the root of that tree. Every node is black, which MS-CFB
    allows.
    """
    black = 1

    def locate(name: str) -> tuple[int, int]:
        payload = streams[name]
        if name in small:
            return mini_start[name], len(payload)
        return big_ids[name][0], len(payload)

    relief_at, relief_size = locate("Relief")
    material_at, material_size = locate("MaterialSize")
    preview_at, preview_size = locate("Preview3D_PNG")
    version_at, version_size = locate("Version")
    root_start = mini_ids[0] if mini_ids else _ENDOFCHAIN
    root_size = mini_stream_size

    # Sid: 0 root, 1 ReliefData, 2 VectorData, 3 PreviewData, 4 VersionData,
    # 5 Relief, 6 MaterialSize, 7 Preview3D_PNG, 8 Version.
    entries = [
        _entry("Root Entry", 5, black, _NOSTREAM, _NOSTREAM, 2, root_start, root_size),
        _entry("ReliefData", 1, black, _NOSTREAM, _NOSTREAM, 5, 0, 0),
        _entry("VectorData", 1, black, 1, 4, 6, 0, 0),
        _entry("PreviewData", 1, black, _NOSTREAM, _NOSTREAM, 7, 0, 0),
        _entry("VersionData", 1, black, 3, _NOSTREAM, 8, 0, 0),
        _entry("Relief", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, relief_at, relief_size),
        _entry("MaterialSize", 2, black, _NOSTREAM, _NOSTREAM, _NOSTREAM, material_at, material_size),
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
