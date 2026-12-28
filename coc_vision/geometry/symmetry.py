from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np

from coc_vision.schema import GRID_SIZE, Building, building_size

KINDS = ("左右", "上下", "转半圈")
WALLS_ALIKE = 0.85
BUILDINGS_ALIKE = 0.6
ENOUGH_BUILDINGS = 40


def mirror_spot(kind: str, tx: int, ty: int, size: int) -> tuple[int, int]:
    last = GRID_SIZE - size
    return {"左右": (ty, tx), "上下": (last - ty, last - tx), "转半圈": (last - tx, last - ty)}[kind]


def mirror_grid(kind: str, grid: np.ndarray) -> np.ndarray:
    return {"左右": grid.T, "上下": grid[::-1, ::-1].T, "转半圈": grid[::-1, ::-1]}[kind]


def symmetry_of_walls(wall: np.ndarray, free: np.ndarray) -> str | None:
    def alike(kind: str) -> float:
        both = wall & mirror_grid(kind, free)
        return float((both & mirror_grid(kind, wall)).sum() / max(both.sum(), 1))

    best = max(KINDS, key=alike)
    return best if alike(best) >= WALLS_ALIKE else None


def symmetry_of_buildings(spots: Iterable[tuple[int, int, int]]) -> str | None:
    spots = set(spots)
    if len(spots) < ENOUGH_BUILDINGS:
        return None
    alike = {k: sum((*mirror_spot(k, *s), s[2]) in spots for s in spots) / len(spots) for k in KINDS}
    best = max(KINDS, key=alike.get)
    return best if alike[best] >= BUILDINGS_ALIKE else None


def opposite_guesses(buildings: Sequence[Building], walls: Iterable[tuple[int, int]], missing: dict[str, int]
                     ) -> list[tuple[str, int, int, bool]]:
    need = Counter({c: n for c, n in missing.items() if n > 0})
    spots = {(b.tx, b.ty, b.size): b.type for b in buildings}
    kind = symmetry_of_buildings(spots) if need else None
    if kind is None:
        return []
    taken = {t for b in buildings for t in b.tiles()} | set(walls)
    empty = []
    for (tx, ty, n), cls in spots.items():
        x, y = mirror_spot(kind, tx, ty, n)
        if (x, y) != (tx, ty) and not taken & {(x + i, y + j) for i in range(n) for j in range(n)}:
            empty.append((x, y, n, cls))
    out = []
    for n in sorted({e[2] for e in empty}, reverse=True):
        rest = [e for e in empty if e[2] == n]
        for cls in {e[3] for e in rest}:
            same = [e for e in rest if e[3] == cls]
            if 0 < len(same) <= need[cls]:
                out += [(cls, x, y, True) for x, y, _, _ in same]
                need[cls] -= len(same)
                rest = [e for e in rest if e[3] != cls]
        kinds = [c for c in need if need[c] > 0 and building_size(c) == n]
        if len(kinds) == 1 and 0 < len(rest) <= need[kinds[0]]:
            out += [(kinds[0], x, y, False) for x, y, _, _ in rest]
    return out
