from __future__ import annotations

import numpy as np
from PIL import Image

from coc_vision.geometry.projection import GridProjection
from coc_vision.schema import GRID_SIZE

HUE, SATURATION, VALUE = (28, 70), (0.30, 0.95), (0.15, 0.72)
LINE_SEED, POST_SEED = 0.30, 0.17
MIN_LINE, MIN_POST = 3, 4
ALIKE = 0.6
MIN_GROUND = 20
ROUNDS = 4
DARK_ROUNDS, DARK_CUT = 2, 0.1


def gold_share(image: Image.Image, projection: GridProjection, p) -> np.ndarray:
    from coc_vision.geometry.walls import _box_mean, _integral

    a = np.asarray(image.convert("RGB"), np.float32) / 255
    high, low = a.max(2), a.min(2)
    spread = high - low
    safe = np.maximum(spread, 1e-6)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    hue = np.where(high == r, ((g - b) / safe) % 6, np.where(high == g, (b - r) / safe + 2, (r - g) / safe + 4)) * 60
    sat = np.where(high > 0, spread / np.maximum(high, 1e-6), 0)
    gold = np.ones(high.shape, dtype=bool)
    for channel, (lo, hi) in ((hue, HUE), (sat, SATURATION), (high, VALUE)):
        gold &= (channel > lo) & (channel < hi)
    half_w, half_h = abs(float(projection.matrix[0, 0])), abs(float(projection.matrix[1, 0]))
    tx, ty = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE))
    x, y = projection.tile_to_pixel(tx + 0.5, ty + 0.5)
    return _box_mean(_integral(gold), x - p.box_x * half_w, y - p.box_top * half_h,
                     x + p.box_x * half_w, y + p.box_bottom * half_h)


def open_cells(occupied: np.ndarray, depth: int = 3) -> np.ndarray:
    n = len(occupied)
    veiled = np.zeros_like(occupied)
    for d in range(depth + 1):
        for a, b in ((d, d), (d + 1, d), (d, d + 1)):
            if a or b:
                veiled[: n - b, : n - a] |= occupied[b:, a:]
    return ~veiled


def neighbours(m: np.ndarray, corners: bool = False) -> np.ndarray:
    q = np.pad(m.astype(int), 1)
    n = len(m)
    steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and (corners or not (a and b))]
    return sum(q[1 + a : n + 1 + a, 1 + b : n + 1 + b] for a, b in steps)


def in_solid_block(m: np.ndarray) -> np.ndarray:
    block = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    out = np.zeros_like(m)
    for a in (slice(None, -1), slice(1, None)):
        for b in (slice(None, -1), slice(1, None)):
            out[a, b] |= block
    return out


def in_long_run(m: np.ndarray, length: int) -> np.ndarray:
    out = np.zeros_like(m)
    for source, target in ((m, out), (m.T, out.T)):
        for row in range(len(m)):
            run = 0
            for i in range(len(m) + 1):
                if i < len(m) and source[row, i]:
                    run += 1
                else:
                    if run >= length:
                        target[row, i - run : i] = True
                    run = 0
    return out


def likeness(patches: np.ndarray, seeds: np.ndarray, ground: np.ndarray) -> float:
    d = patches[seeds] - np.median(patches[ground], axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    pairs = (d @ d.T)[np.triu_indices(len(d), 1)]
    return float(np.median(pairs)) if len(pairs) else 0.0


def with_gold(
    image: Image.Image, projection: GridProjection, scores: np.ndarray, in_picture: np.ndarray,
    occupied: np.ndarray, base: np.ndarray, p,
) -> np.ndarray | None:
    from coc_vision.geometry.walls import _DOWN, _HALF, _UP, _fit_and_score, cell_patches

    n = GRID_SIZE
    free = in_picture & ~occupied
    share = gold_share(image, projection, p)
    clear = open_cells(occupied)
    warm = (share > 0.15) & ~occupied
    line = (free & clear & ~base & (share > LINE_SEED)
            & (neighbours(((share > 0.25) & ~occupied) | base) >= 1) & ~in_solid_block(warm | base))
    post = free & clear & ~base & (share > POST_SEED) & (neighbours(warm | base, corners=True) == 0)
    ground = free & clear & ~base & (share < 0.05) & (scores < 0.05)
    if ground.sum() < MIN_GROUND:
        return None

    patches = cell_patches(image, projection).reshape(n * n, -1)
    kinds = {}
    for name, seeds, least in (("line", line, MIN_LINE), ("post", post, MIN_POST)):
        if seeds.sum() >= least and likeness(patches, seeds.ravel(), ground.ravel()) >= ALIKE:
            kinds[name] = seeds.copy()
    if not kinds:
        return None

    mirrored = patches.reshape(n * n, _UP + _DOWN, 2 * _HALF, 3)[:, :, ::-1].reshape(n * n, -1)
    building = in_picture & occupied
    other = building | (free & (share < 0.10) & ~base)
    for _ in range(ROUNDS):
        score = {}
        for name, seeds in kinds.items():
            yes, no = seeds.ravel(), (other & ~seeds).ravel()
            x = patches
            if name == "line":
                used = yes | no
                x = np.concatenate([patches, mirrored[used]])
                yes, no = np.concatenate([yes, yes[used]]), np.concatenate([no, no[used]])
            score[name] = _fit_and_score(x, yes, no, p.ridge)[: n * n].reshape(n, n)
        top = np.max(list(score.values()), axis=0)
        found = {name: free & ~base & (s > 0) & (s >= top) & (share > 0.08) for name, s in score.items()}
        other = building | (free & ~base & ~np.any(list(found.values()), axis=0))
        kinds = {name: cells for name, cells in found.items() if cells.sum() >= 3}
        if not kinds:
            return None
    gold = np.any(list(kinds.values()), axis=0)
    if "line" in kinds:
        gold &= ~(kinds["line"] & ~clear & (neighbours(gold | base) == 0))
    if not gold.any():
        return None

    dark = base & ~gold
    for _ in range(DARK_ROUNDS):
        no = building | (free & ~dark & ~gold)
        if not dark.any():
            break
        s = _fit_and_score(patches, dark.ravel(), no.ravel(), p.ridge).reshape(n, n)
        dark = free & (s > DARK_CUT) & ~gold
    dark |= base & ~gold & in_long_run(base | gold, 4)
    return fill_hidden_beside(dark | gold, occupied, p.max_hidden_run)


def fill_hidden_beside(wall: np.ndarray, occupied: np.ndarray, max_run: int) -> np.ndarray:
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
                if not (1 < b - a <= max_run + 1 and straight and veil[row, a + 1 : b].all()):
                    continue
                beside = max((source[r, a + 1 : b].mean() for r in (row - 1, row + 1) if 0 <= r < n), default=0)
                if b - a > 2 and beside >= 0.5:
                    continue
                target[row, a + 1 : b] = True
    return out
