from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from coc_vision.geometry.goldwalls import open_cells
from coc_vision.geometry.symmetry import mirror_grid, symmetry_of_walls
from coc_vision.paths import data_dir
from coc_vision.schema import GRID_SIZE

WEIGHTS_FILE, LOOKS_FILE = "wall_context_th19.json", "wall_looks_th19.npz"
ENOUGH = 60
FLAT = 0.04
ALIKE, UNLIKE = 0.75, 0.5
LEARN_ROUNDS, ROUNDS = 2, 2
FEW = 6
GOLDEN = 0.12
MIRROR = 0.6
UNSURE = -1.0
HINT = 1.0
MANY, WHOLE = 250, 0.97


def beside(m: np.ndarray, dx: int, dy: int) -> np.ndarray:
    n = GRID_SIZE
    out = np.zeros((n, n))
    out[max(0, -dy) : n - max(0, dy), max(0, -dx) : n - max(0, dx)] = (
        m[max(0, dy) : n + min(0, dy), max(0, dx) : n + min(0, dx)])
    return out


def unit(patches: np.ndarray, flat: float = 0.0) -> np.ndarray:
    x = patches - patches.mean(1, keepdims=True)
    size = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(size > flat * np.sqrt(x.shape[1]), x / (size + 1e-6), 0)


def wall_look(patches: np.ndarray, wall: np.ndarray, gold: np.ndarray, in_picture: np.ndarray, occupied: np.ndarray,
              ridge: float, bank: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    from coc_vision.geometry.walls import _fit_and_score

    looks, kind_of = bank
    like = unit(patches, FLAT) @ looks.T
    known = like.max(1).reshape(wall.shape)
    kind = kind_of[like.argmax(1)].reshape(wall.shape)
    free, building = in_picture & ~occupied, in_picture & occupied
    seeds = free & (known >= ALIKE)
    if (free & (wall | seeds)).sum() < ENOUGH:
        return None
    golden = gold - np.median(gold[free]) > GOLDEN
    kinds = [wall & ~golden, wall & golden, *(seeds & (kind == k) for k in np.unique(kind_of))]
    other = building | (free & ~wall & ~seeds & (known < UNLIKE))
    look = np.where(free, 2 * known - 1.2, -1.0)
    for _ in range(LEARN_ROUNDS):
        kinds = [k & free for k in kinds]
        kinds = [k for k in kinds if k.sum() >= FEW]
        if not kinds:
            break
        scores = np.array([_fit_and_score(patches, k.ravel(), (other & ~k).ravel(), ridge).reshape(wall.shape) for k in kinds])
        look, best = scores.max(0), scores.argmax(0)
        kinds = [free & (look > 0) & (best == i) for i in range(len(kinds))]
        other = building | (free & (look <= 0))
    return look, known


def features(look: np.ndarray, known: np.ndarray, occupied: np.ndarray, belief: np.ndarray) -> np.ndarray:
    left, right, up, down = beside(belief, -1, 0), beside(belief, 1, 0), beside(belief, 0, -1), beside(belief, 0, 1)
    left2, right2, up2, down2 = beside(belief, -2, 0), beside(belief, 2, 0), beside(belief, 0, -2), beside(belief, 0, 2)
    low, high = np.minimum, np.maximum
    many = high.reduce
    building = occupied.astype(float)
    front = many([beside(building, *d) for d in ((0, 0), (1, 0), (0, 1), (1, 1))])
    farther = many([beside(building, *d) for d in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (2, 3))])

    between = high(low(left, right), low(up, down))
    in_run = high(low(low(left, right), high(left2, right2)), low(low(up, down), high(up2, down2)))
    line_end = many([low(left, left2), low(right, right2), low(up, up2), low(down, down2)])
    around = left + right + up + down
    alone = (around < 0.5).astype(float)
    diagonal = beside(belief, 1, 1) + beside(belief, -1, -1) + beside(belief, 1, -1) + beside(belief, -1, 1)
    lump = many([left * up * beside(belief, -1, -1), left * down * beside(belief, -1, 1),
                 right * up * beside(belief, 1, -1), right * down * beside(belief, 1, 1)])
    corner = many([left * up, left * down, right * up, right * down])
    return np.stack([
        look, high(look, 0), known, front, farther, look * front, look * farther,
        between, in_run, line_end, around, alone, alone * look, diagonal, lump,
        between * front, between * farther, in_run * farther, line_end * front, corner, corner * front,
        known * beside(building, 1, 1),
    ], axis=-1)


@lru_cache(maxsize=1)
def load_weights() -> dict[str, np.ndarray] | None:
    path = data_dir() / WEIGHTS_FILE
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: np.array(raw[k], dtype=float) for k in ("mean", "scale", "weight", "bias")}


@lru_cache(maxsize=1)
def load_looks() -> tuple[np.ndarray, np.ndarray] | None:
    path = data_dir() / LOOKS_FILE
    if not path.is_file():
        return None
    with np.load(path) as f:
        return unit(f["looks"].astype(np.float32)), f["kind"].astype(int)


def chance(x: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    z = (x - w["mean"]) / w["scale"] @ w["weight"] + w["bias"]
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def grown(m: np.ndarray, corners: bool = True) -> np.ndarray:
    near = [beside(m, dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if corners or not dx * dy]
    return np.maximum.reduce(near) > 0


def inner_gaps(taken: np.ndarray) -> np.ndarray:
    free = np.pad(~grown(taken), 1, constant_values=True)
    outside = np.zeros_like(free)
    outside[0] = outside[-1] = outside[:, 0] = outside[:, -1] = True
    while True:
        more = np.maximum.reduce([outside, *(np.roll(outside, step, axis) for step in (-1, 1) for axis in (0, 1))]) & free
        if (more == outside).all():
            return (free & ~outside)[1:-1, 1:-1]
        outside = more


def best_few(score: np.ndarray, among: np.ndarray, n: int) -> np.ndarray:
    order = np.argsort(-np.where(among, score, -np.inf), axis=None, kind="stable")[: min(n, int(among.sum()))]
    out = np.zeros(among.size, bool)
    out[order] = True
    return out.reshape(among.shape)


def top_up(wall: np.ndarray, odds: np.ndarray, free: np.ndarray, in_picture: np.ndarray, occupied: np.ndarray,
           limit: int, kind: str | None) -> np.ndarray:
    short = limit - int(wall.sum())
    if short <= 0 or wall.sum() < MANY or in_picture.mean() < WHOLE:
        return wall
    odds = odds + HINT * grown(inner_gaps(wall | occupied | ~in_picture))
    if kind:
        odds = odds + HINT * mirror_grid(kind, wall)
    more = free & ~wall & (odds > UNSURE)
    return wall | best_few(odds, more, short)


def refine(look: np.ndarray, known: np.ndarray, in_picture: np.ndarray, occupied: np.ndarray,
           limit: int | None = None, weights: dict[str, np.ndarray] | None = None) -> np.ndarray:
    weights = weights or load_weights()
    free = in_picture & ~occupied
    belief = (free & (look > 0)).astype(float)
    for _ in range(ROUNDS):
        belief = np.where(free, chance(features(look, known, occupied, belief), weights), 0.0)
    if kind := symmetry_of_walls(belief > 0.5, free):
        own = np.log(np.clip(belief, 1e-4, 1 - 1e-4) / np.clip(1 - belief, 1e-4, 1))
        other = np.where(mirror_grid(kind, free), mirror_grid(kind, own), 0.0)
        share = np.where(open_cells(occupied), MIRROR / 4, MIRROR)
        belief = np.where(free, 1 / (1 + np.exp(-(own + share * other))), 0.0)
    out = belief > 0.5
    if limit and out.sum() > limit:
        out = best_few(belief, out, limit)
    if limit:
        sure = np.clip(belief, 1e-6, 1 - 1e-6)
        out = top_up(out, np.log(sure / (1 - sure)), free, in_picture, occupied, limit, kind)
    return out
