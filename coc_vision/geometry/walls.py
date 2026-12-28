from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from coc_vision.geometry.goldwalls import gold_share, with_gold
from coc_vision.geometry.projection import GridProjection
from coc_vision.geometry.wallcontext import load_looks, load_weights, refine, wall_look
from coc_vision.schema import GRID_SIZE


@dataclass
class WallParams:
    hue_lo: float = 238.0
    hue_hi: float = 340.0
    sat_lo: float = 0.04
    sat_hi: float = 0.35
    val_lo: float = 0.33
    val_hi: float = 0.65
    texture_min: float = 8.0
    texture_win: int = 7
    box_x: float = 0.55
    box_top: float = 1.5
    box_bottom: float = 0.0
    clutter_start: float = 0.25
    clutter_weight: float = 1.0
    hi: float = 0.14
    lo: float = 0.10
    grow_iters: int = 2
    learn: bool = True
    seed_wall: float = 0.20
    seed_ground: float = 0.05
    min_seeds: int = 30
    learn_rounds: int = 4
    ridge: float = 0.5
    max_hidden_run: int = 8
    gold: bool = True
    context: bool = True
    limit: int | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class WallResult:
    walls: list[tuple[int, int]]
    scores: np.ndarray
    mask: np.ndarray


def stone_mask(image: Image.Image, p: WallParams, hw: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(axis=2)
    d = mx - a.min(axis=2)
    safe = np.maximum(d, 1e-6)
    sat = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0.0)
    h = np.zeros_like(mx)
    is_r = (mx == r) & (d > 1e-6)
    is_g = (mx == g) & ~is_r & (d > 1e-6)
    is_b = (mx == b) & ~is_r & ~is_g & (d > 1e-6)
    h = np.where(is_r, ((g - b) / safe) % 6, h)
    h = np.where(is_g, (b - r) / safe + 2, h)
    h = np.where(is_b, (r - g) / safe + 4, h)
    h = h * 60.0
    gray = (a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)) * 255.0
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    win = p.texture_win if hw is None else max(3, int(round(hw * p.texture_win / 16.0)) | 1)
    textured = _local_mean(gx + gy, win) > p.texture_min
    stone = textured & (
        (sat > p.sat_lo) & (sat < p.sat_hi) & (mx > p.val_lo) & (mx < p.val_hi) & (h > p.hue_lo) & (h < p.hue_hi)
    )
    vivid = (sat > 0.55) & (mx > 0.5)
    return stone, vivid


def _local_mean(a: np.ndarray, k: int) -> np.ndarray:
    pad = np.pad(a, k // 2, mode="edge")
    c = np.pad(pad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _integral(m: np.ndarray) -> np.ndarray:
    s = np.zeros((m.shape[0] + 1, m.shape[1] + 1), dtype=np.float64)
    s[1:, 1:] = m.astype(np.float64).cumsum(0).cumsum(1)
    return s


def _box_mean(ii: np.ndarray, x0, y0, x1, y1) -> np.ndarray:
    h, w = ii.shape[0] - 1, ii.shape[1] - 1
    x0 = np.clip(np.floor(x0).astype(int), 0, w)
    x1 = np.clip(np.ceil(x1).astype(int), 0, w)
    y0 = np.clip(np.floor(y0).astype(int), 0, h)
    y1 = np.clip(np.ceil(y1).astype(int), 0, h)
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    tot = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    return np.where((x1 > x0) & (y1 > y0), tot / area, 0.0)


def cell_scores(image: Image.Image, projection: GridProjection, p: WallParams | None = None):
    p = p or WallParams()
    m = projection.matrix
    hw = abs(m[0, 0])
    stone, vivid = stone_mask(image, p, hw)
    ii_s, ii_v = _integral(stone), _integral(vivid)
    m = projection.matrix
    hw = abs(m[0, 0])
    hh = abs(m[1, 0])
    tx, ty = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE))
    cx, cy = projection.tile_to_pixel(tx + 0.5, ty + 0.5)
    x0, x1 = cx - p.box_x * hw, cx + p.box_x * hw
    y0, y1 = cy - p.box_top * hh, cy + p.box_bottom * hh
    frac = _box_mean(ii_s, x0, y0, x1, y1)
    clutter = _box_mean(ii_v, x0, y0, x1, y1)
    penalty = np.clip(clutter - p.clutter_start, 0, None) * p.clutter_weight
    return np.clip(frac - penalty, 0.0, 1.0), stone


def detect_walls(
    image: Image.Image,
    projection: GridProjection,
    occupied: np.ndarray | None = None,
    params: WallParams | None = None,
) -> WallResult:
    p = params or WallParams()
    image, projection = _usual_size(image, projection)
    scores, stone = cell_scores(image, projection, p)
    in_picture = cells_in_picture(image.size, projection, p)
    ok = in_picture.copy()
    if occupied is not None:
        ok &= ~np.asarray(occupied, dtype=bool)

    wall = learn_from_image(image, projection, scores, ok, p) if p.learn else None
    if wall is None:
        wall = _by_rule(scores, ok, p)
    if occupied is not None:
        occupied = np.asarray(occupied, dtype=bool)
        both = with_gold(image, projection, scores, in_picture, occupied, wall, p) if p.learn and p.gold else None
        wall = both if both is not None else fill_hidden(wall, occupied, p.max_hidden_run)
        if p.learn and p.context and load_looks() and load_weights():
            patches = cell_patches(image, projection).reshape(GRID_SIZE * GRID_SIZE, -1)
            gold = gold_share(image, projection, p)
            seen = wall_look(patches, wall, gold, in_picture, occupied, p.ridge, load_looks())
            if seen is not None:
                wall = refine(*seen, in_picture, occupied, p.limit)
    ys, xs = np.nonzero(wall)
    walls = sorted((int(x), int(y)) for x, y in zip(xs, ys))
    return WallResult(walls, scores, stone)


def _usual_size(image: Image.Image, projection: GridProjection) -> tuple[Image.Image, GridProjection]:
    m = projection.matrix
    half_w, half_h = float(m[0, 0]), float(m[1, 0])
    if 12 <= half_w <= 24:
        return image, projection
    corners = np.array([projection.tile_to_pixel(u, v) for u, v in ((0, 0), (GRID_SIZE, 0), (GRID_SIZE, GRID_SIZE), (0, GRID_SIZE))])
    (left, top), (right, bottom) = corners.min(0), corners.max(0)
    x0, x1 = max(0, int(left - 2 * half_w)), min(image.width, int(right + 2 * half_w))
    y0, y1 = max(0, int(top - 4 * half_h)), min(image.height, int(bottom + 2 * half_h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        x0, y0, x1, y1 = 0, 0, min(2, image.width), min(2, image.height)
    s = 16 / half_w
    size = (max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s)))
    small = image.convert("RGB").crop((x0, y0, x1, y1)).resize(size, Image.BICUBIC)
    moved = m.copy()
    moved[0, 2] -= x0
    moved[1, 2] -= y0
    return small, GridProjection(moved * s)


def cells_in_picture(size: tuple[int, int], projection: GridProjection, p: WallParams) -> np.ndarray:
    m = projection.matrix
    half_w, half_h = abs(float(m[0, 0])), abs(float(m[1, 0]))
    tx, ty = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE))
    x, y = projection.tile_to_pixel(tx + 0.5, ty + 0.5)
    return (
        (x - p.box_x * half_w >= 0) & (x + p.box_x * half_w <= size[0])
        & (y - p.box_top * half_h >= 0) & (y + p.box_bottom * half_h <= size[1])
    )


def _by_rule(scores: np.ndarray, ok: np.ndarray, p: WallParams) -> np.ndarray:
    strong = (scores >= p.hi) & ok
    weak = (scores >= p.lo) & ok
    wall = strong.copy()
    for _ in range(p.grow_iters):
        nb = np.zeros_like(wall)
        nb[1:, :] |= wall[:-1, :]
        nb[:-1, :] |= wall[1:, :]
        nb[:, 1:] |= wall[:, :-1]
        nb[:, :-1] |= wall[:, 1:]
        new = wall | (weak & nb)
        if (new == wall).all():
            break
        wall = new
    gap = np.zeros_like(wall)
    gap[1:-1, :] |= wall[:-2, :] & wall[2:, :]
    gap[:, 1:-1] |= wall[:, :-2] & wall[:, 2:]
    wall |= gap & ok & (scores >= p.lo * 0.5)
    return wall


_A, _B = 8, 6
_UP, _DOWN, _HALF = 16, 3, 7


def cell_patches(image: Image.Image, projection: GridProjection) -> np.ndarray:
    m = projection.matrix
    big = 3
    a, b = _A * big, _B * big
    side, top = 4 * a, 6 * b
    width, height = 2 * (GRID_SIZE * a + side), top + 2 * GRID_SIZE * b + 4 * b
    cx = width // 2
    sx, sy = float(m[0, 0]) / a, float(m[1, 0]) / b
    inverse = (sx, 0, float(m[0, 2]) - cx * sx, 0, sy, float(m[1, 2]) - top * sy)
    canvas = image.convert("RGB").transform((width, height), Image.AFFINE, inverse, Image.BILINEAR).reduce(big)
    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    out = np.empty((GRID_SIZE, GRID_SIZE, (_UP + _DOWN) * 2 * _HALF * 3), dtype=np.float32)
    for ty in range(GRID_SIZE):
        for tx in range(GRID_SIZE):
            x, y = cx // big + (tx - ty) * _A, top // big + (tx + ty + 1) * _B
            out[ty, tx] = pixels[y - _UP : y + _DOWN, x - _HALF : x + _HALF].reshape(-1)
    return out


def _fit_and_score(x: np.ndarray, wall: np.ndarray, ground: np.ndarray, ridge: float) -> np.ndarray:
    weight = wall * (0.5 / wall.sum()) + ground * (0.5 / ground.sum())
    weight = weight.astype(np.float32)
    centered = x - weight @ x
    weighted = centered * weight[:, None]
    gram = weighted.T @ centered
    gram += np.eye(len(gram), dtype=np.float32) * (ridge * np.trace(gram) / len(gram))
    target = np.where(wall, 1.0, -1.0).astype(np.float32)
    return centered @ np.linalg.solve(gram, weighted.T @ target) + weight @ target


def learn_from_image(
    image: Image.Image, projection: GridProjection, scores: np.ndarray, ok: np.ndarray, p: WallParams
) -> np.ndarray | None:
    cells = np.nonzero(ok)
    rule = scores[cells]
    wall, ground = rule >= p.seed_wall, rule <= p.seed_ground
    if min(wall.sum(), ground.sum()) < p.min_seeds:
        return None
    x = cell_patches(image, projection)[cells]
    for _ in range(p.learn_rounds):
        score = _fit_and_score(x, wall, ground, p.ridge)
        wall, ground = score > 0, score <= 0
        if min(wall.sum(), ground.sum()) < p.min_seeds:
            return None
    out = np.zeros_like(ok)
    out[cells] = wall
    return out


def fill_hidden(wall: np.ndarray, occupied: np.ndarray, max_run: int) -> np.ndarray:
    n = len(wall)
    hidden = np.zeros_like(occupied)
    for d in (1, 2):
        hidden[:-d, :-d] |= occupied[d:, d:]
    hidden &= ~occupied
    out = wall.copy()
    for source, target, veil in ((wall, out, hidden), (wall.T, out.T, hidden.T)):
        for row in range(n):
            line = source[row]
            ends = np.nonzero(line)[0]
            for a, b in zip(ends[:-1], ends[1:]):
                straight = a > 0 and line[a - 1] and b < n - 1 and line[b + 1]
                if 1 < b - a <= max_run + 1 and straight and veil[row, a + 1 : b].all():
                    target[row, a + 1 : b] = True
    return out


def draw_walls_overlay(
    image: Image.Image, projection: GridProjection, walls: list[tuple[int, int]], color=(255, 40, 40)
) -> Image.Image:
    from PIL import ImageDraw

    base = image.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for tx, ty in walls:
        poly = [projection.tile_to_pixel(u, v) for u, v in ((tx, ty), (tx + 1, ty), (tx + 1, ty + 1), (tx, ty + 1))]
        d.polygon([(float(x), float(y)) for x, y in poly], fill=color + (110,), outline=color + (255,))
    return Image.alpha_composite(base, layer).convert("RGB")
