from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image

from coc_vision.geometry.goldwalls import gold_share
from coc_vision.geometry.gridfit import shift_origin
from coc_vision.geometry.projection import GridProjection
from coc_vision.geometry.wallcontext import FLAT, load_looks, unit, wall_look
from coc_vision.geometry.walls import WallParams, _fit_and_score, _usual_size, cell_patches, cells_in_picture, detect_walls
from coc_vision.schema import GRID_SIZE

SURE_WALL, ALIKE = 0.5, 0.6
FEW, MANY = 60, 368
STRAY = 4
MARGIN = 8


def keep_walls_inside(
    image: Image.Image, frame: tuple[int, int, int, int], projection: GridProjection,
    buildings: Sequence[tuple[int, int, int]], shifts: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    shifts = list(shifts)
    bank = load_looks()
    if bank is None or len(shifts) < 2:
        return shifts
    m = projection.matrix.copy()
    m[0, 2] -= frame[0]
    m[1, 2] -= frame[1]
    image, projection = image.crop(frame), GridProjection(m)

    n, p = GRID_SIZE, WallParams(context=False)
    occupied, wall = np.zeros((n, n), dtype=bool), np.zeros((n, n), dtype=bool)
    for tx, ty, size in buildings:
        occupied[ty : ty + size, tx : tx + size] = True
    for tx, ty in detect_walls(image, projection, occupied, p).walls:
        wall[ty, tx] = True
    patches, inside = _patches(image, projection, p)
    picture, usual = _usual_size(image, projection)
    seen = wall_look(patches, wall, gold_share(picture, usual, p), inside, occupied, p.ridge, bank)
    if seen is None:
        return shifts
    yes = ((seen[0] > 0) & inside & ~occupied).ravel()
    no = inside.ravel() & ~yes

    us, vs = zip(*shifts)
    corners = {(su, sv) for su in (min(us), max(us)) for sv in (min(vs), max(vs))}
    blocks = [((su, sv), *_patches(image, shift_origin(projection, su, sv), p)) for su, sv in sorted(corners)]
    rest = np.zeros(len(blocks) * n * n, dtype=bool)
    score = _fit_and_score(np.concatenate([patches, *(b[1] for b in blocks)]),
                           np.r_[yes, rest], np.r_[no, rest], p.ridge)[n * n :].reshape(-1, n, n)
    pad = max(max(abs(a), abs(b)) for a, b in shifts)
    found = np.zeros((n + 2 * pad, n + 2 * pad), dtype=bool)
    for ((su, sv), block, visible), s in zip(blocks, score):
        alike = (unit(block, FLAT) @ bank[0].T).max(1).reshape(n, n) >= ALIKE
        found[pad - sv : pad - sv + n, pad - su : pad - su + n] |= visible & (s > SURE_WALL) & alike
    found[pad : pad + n, pad : pad + n] &= ~occupied

    count = [int(found[pad - sv : pad - sv + n, pad - su : pad - su + n].sum()) for su, sv in shifts]
    most = max(count)
    if not FEW <= most <= MANY or found.sum() - most > STRAY:
        return shifts
    return [s for s, c in zip(shifts, count) if c >= most - MARGIN]


def _patches(image: Image.Image, projection: GridProjection, p: WallParams) -> tuple[np.ndarray, np.ndarray]:
    picture, usual = _usual_size(image, projection)
    return cell_patches(picture, usual).reshape(GRID_SIZE * GRID_SIZE, -1), cells_in_picture(picture.size, usual, p)
