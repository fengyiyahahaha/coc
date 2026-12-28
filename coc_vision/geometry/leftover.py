from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from coc_vision.geometry.gaps import HALF_H, HALF_W, SIDE, TOP, canvas_of
from coc_vision.geometry.gridfit import AnchorTable
from coc_vision.geometry.projection import GridProjection
from coc_vision.schema import GRID_SIZE, Building, building_size

BLUR = 3
BUSY = 2.0
EMPTY = 0.6
FLOOR = 0.1
TRUST = 2.0
SMALL = 2
MOST = 6
CENTER_X = GRID_SIZE * HALF_W + SIDE


def likely_spots(
    image: Image.Image, projection: GridProjection, buildings: Sequence[Building], walls: Iterable[tuple[int, int]],
    missing: dict[str, int], table: AnchorTable, frame: tuple[int, int, int, int] | None = None, most: int = MOST,
    hints: Sequence[dict] = (), only_hints: bool = False,
) -> list[dict]:
    need = Counter({c: n for c, n in missing.items() if n > 0 and c in table.top and c in table.width})
    if not need:
        return []
    walls = list(walls)
    free = np.ones((GRID_SIZE, GRID_SIZE), bool)
    for b in buildings:
        free[b.ty : b.ty + b.size, b.tx : b.tx + b.size] = False
    for tx, ty in walls:
        free[ty, tx] = False
    left = unexplained(image, projection, buildings, walls, table, frame)
    trust = {c: np.full((GRID_SIZE - n + 1,) * 2, float(n > SMALL and not only_hints)) for c in need for n in [building_size(c)]}
    for h in hints:
        for c in need:
            if building_size(c) == h["size"]:
                trust[c][h["ty"], h["tx"]] = TRUST
    kinds = {c: sorted(k for k in need if building_size(k) == building_size(c)) for c in need}
    out: list[dict] = []
    while len(out) < most and (found := _best(left, free, [c for c in need if need[c] > 0], table, trust)):
        cls, tx, ty, share = found
        n = building_size(cls)
        need[cls] -= 1
        free[ty : ty + n, tx : tx + n] = False
        x1, y1, x2, y2, _ = _boxes(cls, table)
        left[y1[ty, tx] : y2[ty, tx], x1[ty, tx] : x2[ty, tx]] = 0
        out.append({"size": n, "tx": tx, "ty": ty, "types": kinds[cls], "score": round(min(share, 1.0), 2)})
    return out


def unexplained(
    image: Image.Image, projection: GridProjection, buildings: Sequence[Building], walls: Iterable[tuple[int, int]],
    table: AnchorTable, frame: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    canvas = canvas_of(image, projection) / 255
    x, y = _back_to_picture(projection)
    left, top, right, bottom = frame or (0, 0, *image.size)
    seen = (x >= left) & (x < right) & (y >= top) & (y < bottom)
    dx, dy = 2 * float(projection.matrix[0, 0]) / HALF_W, 2 * float(projection.matrix[1, 0]) / HALF_H
    clear = (x >= left + dx) & (x < right - dx) & (y >= top + dy) & (y < bottom - dy)
    change = np.zeros(canvas.shape[:2], np.float32)
    change[:, 1:] += np.abs(np.diff(canvas, axis=1)).max(2) * (clear[:, 1:] & clear[:, :-1])
    change[1:] += np.abs(np.diff(canvas, axis=0)).max(2) * (clear[1:] & clear[:-1])
    change = _blur(change, BLUR) / np.maximum(_blur(clear.astype(np.float32), BLUR), 0.02)
    tx, ty, in_map = _tiles()
    claimed = np.zeros(change.shape, bool)
    for b in buildings:
        if b.type in table.top and b.type in table.width:
            x1, y1, x2, y2, _ = (a[b.ty, b.tx] if np.ndim(a) else a for a in _boxes(b.type, table))
            claimed[y1:y2, x1:x2] = True
    behind = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    for x, y in walls:
        behind[y, x] = behind[max(y - 1, 0), max(x - 1, 0)] = True
    claimed |= behind[ty, tx] & in_map
    open_ground = change[in_map & seen & ~claimed]
    if not len(open_ground):
        return np.zeros(change.shape, np.float32)
    busy = change > max(BUSY * float(np.median(open_ground)), 0.02)
    return np.where(claimed | ~seen, 0, np.where(busy, 1, -EMPTY)).astype(np.float32)


def share_at(left: np.ndarray, cls: str, tx: int, ty: int, table: AnchorTable) -> float:
    x1, y1, x2, y2, area = _boxes(cls, table)
    return float(left[y1[ty, tx] : y2[ty, tx], x1[ty, tx] : x2[ty, tx]].sum() / area)


def _best(left: np.ndarray, free: np.ndarray, classes: Sequence[str], table: AnchorTable, trust: dict[str, np.ndarray]):
    pixels, tiles = _sums(left), _sums(~free)
    best = None
    for cls in classes:
        n = building_size(cls)
        x1, y1, x2, y2, area = _boxes(cls, table)
        value = (pixels[y2, x2] - pixels[y1, x2] - pixels[y2, x1] + pixels[y1, x1]) * trust[cls]
        taken = tiles[n:, n:] - tiles[:-n, n:] - tiles[n:, :-n] + tiles[:-n, :-n]
        value = np.where((taken == 0) & (value >= FLOOR * area), value, 0)
        ty, tx = np.unravel_index(int(value.argmax()), value.shape)
        if value[ty, tx] > 0 and (best is None or value[ty, tx] > best[0]):
            best = float(value[ty, tx]), cls, int(tx), int(ty), float(value[ty, tx] / area / trust[cls][ty, tx])
    return best and best[1:]


def _sums(a: np.ndarray) -> np.ndarray:
    return np.pad(np.cumsum(np.cumsum(a, 0, dtype=np.float64), 1), ((1, 0), (1, 0)))


def _boxes(cls: str, table: AnchorTable):
    n = building_size(cls)
    ty, tx = np.mgrid[0 : GRID_SIZE - n + 1, 0 : GRID_SIZE - n + 1]
    x, y = CENTER_X + (tx - ty) * HALF_W, TOP + (tx + ty + n) * HALF_H
    e, k = table.offsets(cls)
    half, top = table.width[cls] / 2, table.top[cls]
    height, width = _tiles()[0].shape
    x1, x2 = (np.clip(np.round(x + (e + s * half) * HALF_W).astype(int), 0, width) for s in (-1, 1))
    y1, y2 = (np.clip(np.round(y + v * HALF_H).astype(int), 0, height) for v in (top, k))
    return x1, y1, x2, y2, 2 * half * HALF_W * (k - top) * HALF_H


@lru_cache(maxsize=1)
def _tiles() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = TOP + (2 * GRID_SIZE + 6) * HALF_H, 2 * CENTER_X
    y, x = np.mgrid[0:height, 0:width]
    across, down = (x + 0.5 - CENTER_X) / HALF_W, (y + 0.5 - TOP) / HALF_H
    tx, ty = np.floor((across + down) / 2).astype(int), np.floor((down - across) / 2).astype(int)
    in_map = (tx >= 0) & (ty >= 0) & (tx < GRID_SIZE) & (ty < GRID_SIZE)
    return np.clip(tx, 0, GRID_SIZE - 1), np.clip(ty, 0, GRID_SIZE - 1), in_map


def _back_to_picture(projection: GridProjection) -> tuple[np.ndarray, np.ndarray]:
    m = projection.matrix
    height, width = _tiles()[0].shape
    x = (np.arange(width) + 0.5 - CENTER_X) / HALF_W * float(m[0, 0]) + float(m[0, 2])
    y = (np.arange(height) + 0.5 - TOP) / HALF_H * float(m[1, 0]) + float(m[1, 2])
    return x[None, :], y[:, None]


def _blur(a: np.ndarray, r: int) -> np.ndarray:
    n = 2 * r + 1
    s = _sums(np.pad(a, r, mode="edge"))
    return ((s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]) / n**2).astype(np.float32)
