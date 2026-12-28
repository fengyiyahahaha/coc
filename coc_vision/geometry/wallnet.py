from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from coc_vision.geometry.projection import GridProjection
from coc_vision.geometry.symmetry import symmetry_of_walls
from coc_vision.geometry.wallcontext import best_few, top_up
from coc_vision.schema import GRID_SIZE, Layout

CELL, PAD = 24, 3
MODEL_FILE = "walls.onnx"
Runner = Callable[[np.ndarray, np.ndarray], np.ndarray]


def picture_of(image: Image.Image, projection: GridProjection) -> np.ndarray:
    m, z = projection.matrix, 2 * CELL
    side = (GRID_SIZE + 2 * PAD) * z
    a = [v for row in m[:2] for v in (float(row[0]) / z, float(row[1]) / z, float(row[2]) - PAD * float(row[0] + row[1]))]
    flat = image.convert("RGB").transform((side, side), Image.AFFINE, a, Image.BICUBIC).reduce(2)
    return (np.asarray(flat, np.float32) / 255).transpose(2, 0, 1)[None]


def sizes_of(layout: Layout) -> np.ndarray:
    out = np.zeros((GRID_SIZE, GRID_SIZE), int)
    spots = [(b.tx, b.ty, b.size) for b in layout.buildings]
    for tx, ty, n in spots + [(s["tx"], s["ty"], s["size"]) for s in layout.meta.get("left_out", [])]:
        out[ty : ty + n, tx : tx + n] = n
    return out


def cells_shown(projection: GridProjection, frame: tuple[int, int, int, int]) -> np.ndarray:
    ty, tx = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]
    x, y = projection.tile_to_pixel(tx + 0.5, ty + 0.5)
    return (x >= frame[0]) & (x < frame[2]) & (y >= frame[1]) & (y < frame[3])


def around_of(sizes: np.ndarray, shown: np.ndarray) -> np.ndarray:
    layers = np.stack([sizes == 0, sizes == 2, sizes == 3, sizes == 4, shown]).astype(np.float32)
    return np.pad(layers, ((0, 0), (PAD, PAD), (PAD, PAD)))[None]


def walls_from(belief: np.ndarray, sizes: np.ndarray, shown: np.ndarray, limit: int) -> list[tuple[int, int]]:
    occupied = sizes > 0
    free = shown & ~occupied
    odds = np.where(free, np.asarray(belief, float).reshape(GRID_SIZE, GRID_SIZE), -30.0)
    wall = odds > 0
    kind = symmetry_of_walls(wall, free)
    if wall.sum() > limit:
        wall = best_few(odds, wall, limit)
    wall = top_up(wall, odds, free, shown, occupied, limit, kind)
    return sorted((int(x), int(y)) for y, x in np.argwhere(wall))


@lru_cache(maxsize=1)
def pc_runner(path: str | None = None) -> Runner | None:
    file = Path(path) if path else Path(__file__).resolve().parents[2] / "mobile_assets" / MODEL_FILE
    if not file.is_file():
        return None
    try:
        import onnxruntime
    except ImportError:
        return None
    session = onnxruntime.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    return lambda picture, around: session.run(None, {"picture": picture, "around": around})[0]
