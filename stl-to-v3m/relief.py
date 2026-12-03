"""Orient an STL, scale it in millimetres, and rasterize a relief height grid."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

FACES = ("+Z", "-Z", "+X", "-X", "+Y", "-Y")
TURNS = (0, 90, 180, 270)

# Pixels across the longest side. The cap keeps the preview and the file small.
DEFAULT_RESOLUTION = 200
MIN_RESOLUTION = 8
MAX_RESOLUTION = 400
# Triangles smaller than this many samples are walked in plain arithmetic.
# Larger ones use the array path. Both write the same heights.
_SMALL_SPAN = 64

_cache_lock = threading.Lock()
_cached_tris: np.ndarray | None = None
_cached_key: tuple | None = None
_cached_pooled: np.ndarray | None = None
_cached_meta: tuple | None = None


class ReliefError(ValueError):
    """The mesh cannot be turned into a relief with these settings."""


@dataclass(frozen=True)
class Relief:
    """One height per cell, in millimetres above the zero plane."""

    heights: np.ndarray  # float32, shape (ny, nx), row 0 is minimum Y
    width_mm: float
    height_mm: float
    depth_mm: float  # scaled model height before the zero plane
    relief_z_mm: float  # tallest cell, what the V3M file stores as Z
    zero_mm: float
    natural_x: float
    natural_y: float
    natural_z: float

    @property
    def nx(self) -> int:
        return int(self.heights.shape[1])

    @property
    def ny(self) -> int:
        return int(self.heights.shape[0])


def build_relief(
    tris: np.ndarray,
    face: str = "+Z",
    turn: int = 0,
    *,
    tilt_x: float = 0,
    tilt_y: float = 0,
    width_mm: float | None = None,
    height_mm: float | None = None,
    depth_mm: float | None = None,
    resolution: int = DEFAULT_RESOLUTION,
    zero_mm: float = 0.0,
    progress=None,
) -> Relief:
    """Scale uniformly in XY, scale Z on its own, then keep the max Z above the plane.

    ``width_mm`` drives the XY scale when it is set. ``height_mm`` drives it only
    when width is omitted. Omit both to keep the mesh's own XY size. The zero
    plane is millimetres above the lowest point after orientation and scale;
    0 keeps the full model height.

    ``tilt_x`` and ``tilt_y`` are whole degrees, applied after the face is up
    and before the quarter-turn. ``progress(fraction)`` runs from 0 to 1 while
    the grid is rasterized. A later call with the same mesh, face, tilt, size
    and resolution reuses that grid and only moves the zero plane.
    """
    if face not in FACES:
        raise ReliefError(f"Face must be one of {', '.join(FACES)}.")
    if turn not in TURNS:
        raise ReliefError("Turn must be 0, 90, 180 or 270 degrees.")
    pitch = _whole_degrees(tilt_x, "Tilt about X")
    roll = _whole_degrees(tilt_y, "Tilt about Y")
    if tris.ndim != 3 or tris.shape[1:] != (3, 3):
        raise ReliefError("Expected a triangle array of shape (n, 3, 3).")
    if zero_mm < 0:
        raise ReliefError("The zero plane cannot sit below the lowest point.")
    if width_mm is not None and width_mm <= 0:
        raise ReliefError("Width must be greater than 0 mm.")
    if width_mm is None and height_mm is not None and height_mm <= 0:
        raise ReliefError("Height must be greater than 0 mm.")
    if depth_mm is not None and depth_mm < 0:
        raise ReliefError("Depth must be 0 mm or greater.")

    key = _raster_key(face, turn, pitch, roll, width_mm, height_mm, depth_mm, resolution)
    with _cache_lock:
        cached = _cached_tris is tris and _cached_key == key and _cached_pooled is not None
        pooled = _cached_pooled
        meta = _cached_meta
    if cached and pooled is not None and meta is not None:
        natural_x, natural_y, natural_z, size_x, size_y, scaled_depth = meta
        if progress is not None:
            progress(1.0)
    else:
        oriented = _orient(tris, face, turn, pitch, roll)
        minimum = oriented.min(axis=(0, 1))
        maximum = oriented.max(axis=(0, 1))
        natural = maximum - minimum
        natural_x, natural_y, natural_z = (float(v) for v in natural)
        if natural_x <= 0 or natural_y <= 0:
            raise ReliefError("This mesh has no area in X or Y after that orientation.")
        if width_mm is not None:
            scale_xy = float(width_mm) / natural_x
        elif height_mm is not None:
            scale_xy = float(height_mm) / natural_y
        else:
            scale_xy = 1.0
        if depth_mm is None:
            scaled_depth = natural_z
        else:
            scaled_depth = float(depth_mm)
        scale_z = (scaled_depth / natural_z) if natural_z > 0 else 1.0
        sized = np.empty_like(oriented)
        sized[..., 0] = (oriented[..., 0] - minimum[0]) * scale_xy
        sized[..., 1] = (oriented[..., 1] - minimum[1]) * scale_xy
        sized[..., 2] = (oriented[..., 2] - minimum[2]) * scale_z
        size_x = natural_x * scale_xy
        size_y = natural_y * scale_xy
        nx, ny = grid_shape(size_x, size_y, resolution)
        if progress is not None:
            progress(0.0)
        pooled = _rasterize_pooled(sized, size_x, size_y, nx, ny, progress)
        meta = (natural_x, natural_y, natural_z, size_x, size_y, scaled_depth)
        _store_raster(tris, key, pooled, meta)

    zero = min(float(zero_mm), scaled_depth)
    heights = _heights_above(pooled, zero)
    relief_z = float(heights.max()) if heights.size else 0.0
    return Relief(
        heights=heights,
        width_mm=float(size_x),
        height_mm=float(size_y),
        depth_mm=float(scaled_depth),
        relief_z_mm=relief_z,
        zero_mm=zero,
        natural_x=natural_x,
        natural_y=natural_y,
        natural_z=natural_z,
    )


def _raster_key(
    face: str,
    turn: int,
    pitch: int,
    roll: int,
    width_mm: float | None,
    height_mm: float | None,
    depth_mm: float | None,
    resolution: int,
) -> tuple:
    """Everything that changes the raster. The zero plane is not part of it."""
    clamped = max(MIN_RESOLUTION, min(MAX_RESOLUTION, int(resolution)))
    return (
        face,
        turn,
        pitch,
        roll,
        None if width_mm is None else float(width_mm),
        None if height_mm is None else float(height_mm),
        None if depth_mm is None else float(depth_mm),
        clamped,
    )


def _store_raster(tris: np.ndarray, key: tuple, pooled: np.ndarray, meta: tuple) -> None:
    global _cached_tris, _cached_key, _cached_pooled, _cached_meta
    with _cache_lock:
        _cached_tris = tris
        _cached_key = key
        _cached_pooled = pooled
        _cached_meta = meta


def grid_shape(size_x: float, size_y: float, resolution: int) -> tuple[int, int]:
    """Pixel counts. ``resolution`` is the number of cells on the longest side."""
    longest = max(MIN_RESOLUTION, min(MAX_RESOLUTION, int(resolution)))
    if size_x >= size_y:
        nx = longest
        ny = max(1, int(round(longest * size_y / size_x)))
    else:
        ny = longest
        nx = max(1, int(round(longest * size_x / size_y)))
    return nx, ny


def rasterize_max_z(
    tris: np.ndarray,
    size_x: float,
    size_y: float,
    nx: int,
    ny: int,
    zero: float,
    progress=None,
) -> np.ndarray:
    """Maximum Z above ``zero`` in each cell, or 0 where the mesh misses the cell.

    Each cell is sampled at the centres of a 2×2 split, and every vertex is
    written into its cell, so a peak that sits between centres is kept.
    """
    pooled = _rasterize_pooled(tris, size_x, size_y, nx, ny, progress)
    return _heights_above(pooled, zero)


def _rasterize_pooled(
    tris: np.ndarray,
    size_x: float,
    size_y: float,
    nx: int,
    ny: int,
    progress=None,
) -> np.ndarray:
    """Maximum surface Z in each cell, before the zero plane. Misses stay −inf."""
    sample = 2
    gx, gy = nx * sample, ny * sample
    zbuf = np.full((gy, gx), -np.inf, dtype=np.float64)
    count = int(tris.shape[0])
    step = max(1, count // 40)
    for index, tri in enumerate(tris):
        _splat_triangle(zbuf, tri, size_x, size_y)
        if progress is not None and (index == count - 1 or index % step == 0):
            progress((index + 1) / max(count, 1))
    vertices = tris.reshape(-1, 3)
    ix = np.clip(np.floor(vertices[:, 0] / size_x * gx).astype(np.int32), 0, gx - 1)
    iy = np.clip(np.floor(vertices[:, 1] / size_y * gy).astype(np.int32), 0, gy - 1)
    np.maximum.at(zbuf, (iy, ix), vertices[:, 2])
    return zbuf.reshape(ny, sample, nx, sample).max(axis=(1, 3))


def _heights_above(pooled: np.ndarray, zero: float) -> np.ndarray:
    out = np.zeros(pooled.shape, dtype=np.float32)
    above = pooled > zero
    out[above] = (pooled[above] - zero).astype(np.float32)
    return out


def _splat_triangle(zbuf: np.ndarray, tri: np.ndarray, size_x: float, size_y: float) -> None:
    """Write one triangle. Small ones use scalar samples; the values match the array path."""
    if not _splat_small(zbuf, tri, size_x, size_y):
        _splat_dense(zbuf, tri, size_x, size_y)


def _splat_small(zbuf: np.ndarray, tri: np.ndarray, size_x: float, size_y: float) -> bool:
    gy, gx = zbuf.shape
    x0, y0, z0 = float(tri[0, 0]), float(tri[0, 1]), float(tri[0, 2])
    x1, y1, z1 = float(tri[1, 0]), float(tri[1, 1]), float(tri[1, 2])
    x2, y2, z2 = float(tri[2, 0]), float(tri[2, 1]), float(tri[2, 2])
    minx = x0 if x0 < x1 else x1
    if x2 < minx:
        minx = x2
    maxx = x0 if x0 > x1 else x1
    if x2 > maxx:
        maxx = x2
    miny = y0 if y0 < y1 else y1
    if y2 < miny:
        miny = y2
    maxy = y0 if y0 > y1 else y1
    if y2 > maxy:
        maxy = y2
    ix0 = max(0, int(np.floor(minx / size_x * gx)))
    ix1 = min(gx, int(np.ceil(maxx / size_x * gx)))
    iy0 = max(0, int(np.floor(miny / size_y * gy)))
    iy1 = min(gy, int(np.ceil(maxy / size_y * gy)))
    if ix0 >= ix1 or iy0 >= iy1:
        return True
    span = (iy1 - iy0) * (ix1 - ix0)
    if span > _SMALL_SPAN:
        return False
    p0, p1, p2 = tri
    area = _cross(p0, p1, p2[0], p2[1])
    if abs(area) < 1e-14:
        return True
    a0, b0, c0 = _edge_coeff(p1, p2)
    a1, b1, c1 = _edge_coeff(p2, p0)
    a2, b2, c2 = _edge_coeff(p0, p1)
    eps = 1e-8 * (abs(area) + 1.0)
    sx = size_x / gx
    sy = size_y / gy
    positive = area >= 0
    for iy in range(iy0, iy1):
        y = (iy + 0.5) * sy
        row = zbuf[iy]
        for ix in range(ix0, ix1):
            x = (ix + 0.5) * sx
            w0 = (a0 * x + b0 * y) + c0
            w1 = (a1 * x + b1 * y) + c1
            w2 = (a2 * x + b2 * y) + c2
            if positive:
                inside = (w0 >= -eps) and (w1 >= -eps) and (w2 >= -eps)
            else:
                inside = (w0 <= eps) and (w1 <= eps) and (w2 <= eps)
            if not inside:
                continue
            height = ((w0 * z0 + w1 * z1) + w2 * z2) / area
            if height > row[ix]:
                row[ix] = height
    return True


def _splat_dense(zbuf: np.ndarray, tri: np.ndarray, size_x: float, size_y: float) -> None:
    gy, gx = zbuf.shape
    p0, p1, p2 = tri
    minx, maxx = float(tri[:, 0].min()), float(tri[:, 0].max())
    miny, maxy = float(tri[:, 1].min()), float(tri[:, 1].max())
    ix0 = max(0, int(np.floor(minx / size_x * gx)))
    ix1 = min(gx, int(np.ceil(maxx / size_x * gx)))
    iy0 = max(0, int(np.floor(miny / size_y * gy)))
    iy1 = min(gy, int(np.ceil(maxy / size_y * gy)))
    if ix0 >= ix1 or iy0 >= iy1:
        return
    area = _cross(p0, p1, p2[0], p2[1])
    # A wall seen edge-on has no area in the plan. Its vertices are splatted later.
    if abs(area) < 1e-14:
        return
    a0, b0, c0 = _edge_coeff(p1, p2)
    a1, b1, c1 = _edge_coeff(p2, p0)
    a2, b2, c2 = _edge_coeff(p0, p1)
    eps = 1e-8 * (abs(area) + 1.0)
    xx = (np.arange(ix0, ix1) + 0.5) * (size_x / gx)
    z0, z1, z2 = float(p0[2]), float(p1[2]), float(p2[2])

    def paint(xs: np.ndarray, y: float, row: np.ndarray) -> None:
        w0 = a0 * xs + (b0 * y + c0)
        w1 = a1 * xs + (b1 * y + c1)
        w2 = a2 * xs + (b2 * y + c2)
        if area >= 0:
            mask = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
        else:
            mask = (w0 <= eps) & (w1 <= eps) & (w2 <= eps)
        if not mask.any():
            return
        height = (w0 * z0 + w1 * z1 + w2 * z2) / area
        np.maximum(row, np.where(mask, height, -np.inf), out=row)

    span = (iy1 - iy0) * (ix1 - ix0)
    if span > 200_000:
        for iy in range(iy0, iy1):
            paint(xx, (iy + 0.5) * (size_y / gy), zbuf[iy, ix0:ix1])
        return
    yy = (np.arange(iy0, iy1) + 0.5) * (size_y / gy)
    w0 = a0 * xx[None, :] + b0 * yy[:, None] + c0
    w1 = a1 * xx[None, :] + b1 * yy[:, None] + c1
    w2 = a2 * xx[None, :] + b2 * yy[:, None] + c2
    if area >= 0:
        mask = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
    else:
        mask = (w0 <= eps) & (w1 <= eps) & (w2 <= eps)
    height = (w0 * z0 + w1 * z1 + w2 * z2) / area
    block = zbuf[iy0:iy1, ix0:ix1]
    np.maximum(block, np.where(mask, height, -np.inf), out=block)


def _cross(a: np.ndarray, b: np.ndarray, px: float, py: float) -> float:
    return (px - a[0]) * (b[1] - a[1]) - (py - a[1]) * (b[0] - a[0])


def _edge_coeff(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """``a_coef * x + b_coef * y + c`` is the edge function of segment a → b."""
    coef_x = float(b[1] - a[1])
    coef_y = float(a[0] - b[0])
    constant = float(-a[0] * coef_x - a[1] * coef_y)
    return coef_x, coef_y, constant


def _whole_degrees(value: float, name: str) -> int:
    """Accept a whole number of degrees and fold it into -180..180."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ReliefError(f"{name} must be a whole number of degrees.") from None
    if not np.isfinite(number) or not number.is_integer():
        raise ReliefError(f"{name} must be a whole number of degrees.")
    degrees = int(number) % 360
    if degrees > 180:
        degrees -= 360
    return degrees


def _orient(tris: np.ndarray, face: str, turn: int, tilt_x: int = 0, tilt_y: int = 0) -> np.ndarray:
    """Face up, then tilt about X, then about Y, then the quarter-turn about Z.

    Rotations are right-handed. +90° about X is the same turn as choosing +Y
    up: the original +Y axis points to +Z. +90° about Y is the same turn as
    choosing −X up. The quarter-turn is counter-clockwise looking down.
    """
    x = tris[..., 0]
    y = tris[..., 1]
    z = tris[..., 2]
    if face == "+Z":
        xr, yr, zr = x, y, z
    elif face == "-Z":
        xr, yr, zr = x, -y, -z
    elif face == "+Y":
        xr, yr, zr = x, -z, y
    elif face == "-Y":
        xr, yr, zr = x, z, -y
    elif face == "+X":
        xr, yr, zr = -z, y, x
    else:  # -X
        xr, yr, zr = z, y, -x
    xr, yr, zr = _rotate_x(xr, yr, zr, tilt_x)
    xr, yr, zr = _rotate_y(xr, yr, zr, tilt_y)
    if turn == 90:
        xr, yr = -yr, xr
    elif turn == 180:
        xr, yr = -xr, -yr
    elif turn == 270:
        xr, yr = yr, -xr
    return np.stack((xr, yr, zr), axis=-1)


def _rotate_x(x: np.ndarray, y: np.ndarray, z: np.ndarray, degrees: int):
    if degrees % 360 == 0:
        return x, y, z
    radians = np.deg2rad(degrees)
    cosine, sine = np.cos(radians), np.sin(radians)
    return x, y * cosine - z * sine, y * sine + z * cosine


def _rotate_y(x: np.ndarray, y: np.ndarray, z: np.ndarray, degrees: int):
    if degrees % 360 == 0:
        return x, y, z
    radians = np.deg2rad(degrees)
    cosine, sine = np.cos(radians), np.sin(radians)
    return x * cosine + z * sine, y, -x * sine + z * cosine
