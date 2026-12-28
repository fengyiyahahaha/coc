from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
from PIL import Image

from coc_vision.detect.evidence import Pick, occupied_by
from coc_vision.geometry.projection import GridProjection
from coc_vision.geometry.symmetry import mirror_spot, symmetry_of_buildings
from coc_vision.schema import GRID_SIZE, building_size

SIZES = (3, 4)
FAINT = 0.002
GROUP = 3
ALIKE = 0.4
STAND_OUT = 0.1
TOTAL = 0.03
PINK = 0.1
SINGLE = 0.04

HALF_W, HALF_H = 8, 6
TOP, SIDE = 14 * HALF_H, 6 * HALF_W
SHARPER = 3


def canvas_of(image: Image.Image, projection: GridProjection) -> np.ndarray:
    m = projection.matrix
    a, b = HALF_W * SHARPER, HALF_H * SHARPER
    width, height = 2 * (GRID_SIZE * HALF_W + SIDE), TOP + (2 * GRID_SIZE + 6) * HALF_H
    left = (GRID_SIZE * HALF_W + SIDE) * SHARPER
    sx, sy = float(m[0, 0]) / a, float(m[1, 0]) / b
    data = (sx, 0, float(m[0, 2]) - left * sx, 0, sy, float(m[1, 2]) - TOP * SHARPER * sy)
    big = image.convert("RGB").transform((width * SHARPER, height * SHARPER), Image.AFFINE, data, Image.BICUBIC)
    return np.asarray(big.reduce(SHARPER), np.float32)


def looks_of(canvas: np.ndarray, size: int, cells: Sequence[tuple[int, int]]) -> np.ndarray:
    up, down, half = round(size * HALF_H * 1.2), size * HALF_H, size * HALF_W
    y, x = np.mgrid[0 : up + down, 0 : 2 * half]
    side = np.abs((x + 0.5 - half) / half)
    lower = (y + 0.5 - up) / down
    weight = ((side + np.maximum(lower, 0)) <= 1.02) * np.where(lower < 0, np.where(side < 0.75, 0.6, 0.0), 1.0)
    weight = weight.astype(np.float32)[:, :, None]
    out = np.empty((len(cells), weight.size * 3), np.float32)
    for i, (tx, ty) in enumerate(cells):
        left = GRID_SIZE * HALF_W + SIDE + (tx - ty) * HALF_W - half
        top = max(0, TOP + (tx + ty + size) * HALF_H - up)
        patch = canvas[top : top + up + down, left : left + 2 * half]
        mean = (patch * weight).sum((0, 1)) / weight.sum()
        out[i] = ((patch - mean) * np.sqrt(weight)).ravel()
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-6)


def most_alike(looks: np.ndarray, cells: Sequence[tuple[int, int]], size: int, count: int):
    like = looks @ looks.T
    xy = np.array(cells)
    best = None
    for a in range(len(cells)):
        group = [a]
        for b in np.argsort(-like[a]):
            if len(group) > count:
                break
            if b != a and (np.abs(xy[group] - xy[b]).max(1) >= size).all():
                group.append(int(b))
        if len(group) < count:
            continue
        inside = like[np.ix_(group[:count], group[:count])][np.triu_indices(count, 1)].min()
        outside = like[a, group[count]] if len(group) > count else 0.0
        value = inside - 0.5 * max(outside, 0)
        if best is None or value > best[0]:
            best = value, group[:count], float(inside), float(outside)
    return None if best is None else best[1:]


def pink_and_gold(canvas: np.ndarray, size: int, cells: Sequence[tuple[int, int]]) -> tuple[float, float]:
    total = np.zeros(2)
    for tx, ty in cells:
        x, y = GRID_SIZE * HALF_W + SIDE + (tx - ty) * HALF_W, TOP + (tx + ty + size) * HALF_H
        p = canvas[max(0, y - int(1.6 * size * HALF_H)) : y + size * HALF_H, x - size * HALF_W : x + size * HALF_W] / 255
        high, spread = p.max(2), p.max(2) - p.min(2) + 1e-6
        r, g, b = p[..., 0], p[..., 1], p[..., 2]
        hue = np.where(high == r, ((g - b) / spread) % 6,
                       np.where(high == g, (b - r) / spread + 2, (r - g) / spread + 4)) * 60
        vivid = (spread / np.maximum(high, 1e-6) > 0.35) & (high > 0.35)
        total += [(vivid & (hue > 275) & (hue < 335)).mean(), (vivid & (hue > 35) & (hue < 58)).mean()]
    return tuple(total / len(cells))


def _which(kinds: list[str], canvas: np.ndarray, size: int, cells) -> str | None:
    pink, gold = pink_and_gold(canvas, size, cells)
    contents = "elixir_storage" if pink >= PINK else "gold_storage" if pink < PINK / 2 and gold >= PINK else None
    if contents in kinds:
        return contents
    others = [c for c in kinds if c not in ("elixir_storage", "gold_storage")]
    return others[0] if len(others) == 1 and len(kinds) == 1 else None


def _nudge(spots, faint: np.ndarray, free: np.ndarray, canvas: np.ndarray, size: int):
    def value(shift):
        cells = [(x + shift[0], y + shift[1]) for x, y in spots]
        if not all(0 <= x < free.shape[1] and 0 <= y < free.shape[0] and free[y, x] for x, y in cells):
            return -1.0, cells
        looks = looks_of(canvas, size, cells)
        if (looks @ looks.T).min() < ALIKE:
            return -1.0, cells
        return float(sum(faint[y, x] for x, y in cells)) * (1.0 if shift == (0, 0) else 0.8), cells

    return max((value((dx, dy)) for dx in (0, -1, 1) for dy in (0, -1, 1)), key=lambda t: t[0])[1]


def _with_neighbours(m: np.ndarray) -> np.ndarray:
    q = np.pad(m, 1)
    out = np.zeros_like(m)
    for a in (0, 1, 2):
        for b in (0, 1, 2):
            out |= q[a : a + m.shape[0], b : b + m.shape[1]]
    return out


def _free(picks: Sequence[Pick], size: int) -> np.ndarray:
    n = GRID_SIZE - size + 1
    used = np.pad(np.cumsum(np.cumsum(occupied_by(picks), 0), 1), ((1, 0), (1, 0)))
    return (used[size:, size:] - used[:-size, size:] - used[size:, :-size] + used[:-size, :-size])[:n, :n] == 0


def across(evidence: np.ndarray, names: Sequence[str], picks: Sequence[Pick], limits: dict[str, int]) -> list[Pick]:
    sure = [p for p in picks if p.conf >= 0.5]
    kind = symmetry_of_buildings((p.tx, p.ty, building_size(p.type)) for p in sure)
    if kind is None:
        return []
    added: list[Pick] = []
    count, taken = Counter(p.type for p in picks), occupied_by(picks)
    for p in sorted(sure, key=lambda p: -p.conf):
        size = building_size(p.type)
        tx, ty = mirror_spot(kind, p.tx, p.ty, size)
        rows = [i for i, c in enumerate(names) if building_size(c) == size]
        if taken[ty : ty + size, tx : tx + size].any() or evidence[rows, ty, tx].max() < FAINT:
            continue
        gap = {names[i]: limits.get(names[i], 0) - count[names[i]] for i in rows if names[i] != "hidden_tesla"}
        gap = {c: k for c, k in gap.items() if k > 0}
        cls = p.type if p.type in gap else next(iter(gap)) if sum(gap.values()) == 1 else None
        if cls:
            added.append(Pick(cls, tx, ty, 0.2, "inferred"))
            count[cls] += 1
            taken[ty : ty + size, tx : tx + size] = True
    return added


def fill_gaps(
    image: Image.Image, projection: GridProjection, evidence: np.ndarray, names: Sequence[str],
    picks: Sequence[Pick], limits: dict[str, int],
) -> list[Pick]:
    added = across(evidence, names, picks, limits)
    canvas = None
    count = Counter(p.type for p in [*picks, *added])
    for size in SIZES:
        rows = [i for i, c in enumerate(names) if building_size(c) == size]
        gap = {names[i]: limits.get(names[i], 0) - count[names[i]] for i in rows}
        gap = {c: k for c, k in gap.items() if k > 0}
        if not gap:
            continue
        n = GRID_SIZE - size + 1
        faint = evidence[rows][:, :n, :n].max(0)

        for k in sorted({k for k in gap.values() if k >= GROUP}, reverse=True):
            while any(v == k for v in gap.values()):
                if canvas is None:
                    canvas = canvas_of(image, projection)
                free = _free([*picks, *added], size)
                cells = [(int(x), int(y)) for y, x in zip(*np.nonzero(free & _with_neighbours(faint >= FAINT)))]
                if len(cells) < k:
                    break
                found = most_alike(looks_of(canvas, size, cells), cells, size, k)
                if found is None:
                    break
                group, inside, outside = found
                spots = _nudge([cells[i] for i in group], faint, free, canvas, size)
                hints = np.array([faint[y, x] for x, y in spots])
                kind = _which([c for c, v in gap.items() if v == k], canvas, size, spots)
                if (kind is None or inside < ALIKE or inside - outside < STAND_OUT
                        or hints.sum() < TOTAL or (hints >= FAINT).sum() * 2 < k):
                    break
                added += [Pick(kind, x, y, float(inside) * 0.5, "inferred") for x, y in spots]
                del gap[kind]

        if sum(gap.values()) == 1:
            left = np.where(_free([*picks, *added], size), faint, 0)
            y, x = (int(v) for v in np.unravel_index(int(left.argmax()), left.shape))
            top = float(left[y, x])
            left[max(0, y - size + 1) : y + size, max(0, x - size + 1) : x + size] = 0
            if top >= SINGLE and top >= 3 * float(left.max()):
                added.append(Pick(next(iter(gap)), x, y, min(top, 0.2), "inferred"))
    return added
