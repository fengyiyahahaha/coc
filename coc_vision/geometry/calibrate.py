from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from coc_vision.geometry.projection import GridProjection
from coc_vision.geometry.snap import AnchorRule, get_anchor
from coc_vision.schema import BUILDINGS, GRID_SIZE, Detection, building_size

CORNER_TILES: dict[str, tuple[int, int]] = {
    "top": (0, 0),
    "right": (GRID_SIZE, 0),
    "bottom": (GRID_SIZE, GRID_SIZE),
    "left": (0, GRID_SIZE),
}


def from_corners(corners: Mapping[str, Sequence[float]]) -> GridProjection:
    unknown = [name for name in corners if name not in CORNER_TILES]
    if unknown:
        raise ValueError(f"不认识的角名 {unknown}，只能用 {list(CORNER_TILES)}")
    if len(corners) < 3:
        raise ValueError("至少要给 3 个角")

    names = list(corners)
    tile_points = [CORNER_TILES[name] for name in names]
    pixel_points = [(float(corners[name][0]), float(corners[name][1])) for name in names]
    return GridProjection.from_points(tile_points, pixel_points)


def corner_errors(
    projection: GridProjection, corners: Mapping[str, Sequence[float]]
) -> dict[str, float]:
    errors: dict[str, float] = {}
    for name, pixel in corners.items():
        u, v = CORNER_TILES[name]
        x, y = projection.tile_to_pixel(u, v)
        errors[name] = math.hypot(x - float(pixel[0]), y - float(pixel[1]))
    return errors


@dataclass
class RefineResult:

    projection: GridProjection
    shift: tuple[float, float] = (0.0, 0.0)
    scale: float = 1.0
    rms_before: float = float("nan")
    rms_after: float = float("nan")
    used: int = 0
    message: str = ""


def refine_with_detections(
    projection: GridProjection,
    detections: Sequence[Detection],
    anchor: AnchorRule | str | None = None,
    max_shift: float = 0.5,
    shift_step: float = 0.02,
    scale_range: float = 0.0,
    scale_step: float = 0.0025,
    min_detections: int = 4,
) -> RefineResult:
    if not 0 < max_shift <= 0.5:
        raise ValueError("max_shift 必须在 (0, 0.5] 之间：超过半格的偏移和反方向的小偏移无法区分")
    if shift_step <= 0 or scale_step <= 0 or scale_range < 0:
        raise ValueError("shift_step、scale_step 必须是正数，scale_range 不能是负数")

    rule = get_anchor(anchor)
    usable = [d for d in detections if d.cls in BUILDINGS]
    if len(usable) < min_detections:
        return RefineResult(
            projection=projection,
            used=len(usable),
            message="可用的检测只有 %d 个，少于 %d 个，不做微调" % (len(usable), min_detections),
        )

    sizes = [building_size(d.cls) for d in usable]
    weights = np.array([max(float(d.conf), 0.0) for d in usable], dtype=np.float64)
    if weights.sum() <= 0:
        weights = np.ones(len(usable), dtype=np.float64)

    anchor_pixels = np.array([rule.anchor_pixel(d) for d in usable], dtype=np.float64)
    center_x, center_y = anchor_pixels.mean(axis=0)

    def estimates_under(candidate: GridProjection) -> tuple[np.ndarray, np.ndarray]:
        pairs = [rule.estimate(d, n, candidate) for d, n in zip(usable, sizes)]
        return (
            np.array([p[0] for p in pairs], dtype=np.float64),
            np.array([p[1] for p in pairs], dtype=np.float64),
        )

    us0, vs0 = estimates_under(projection)
    rms_before = _rms_to_grid(us0, vs0, weights)

    scales = [1.0]
    if scale_range > 0:
        steps = int(math.floor(scale_range / scale_step + 1e-9))
        scales = [1.0 + k * scale_step for k in range(-steps, steps + 1)]
        scales.sort(key=lambda s: abs(s - 1.0))

    best: tuple[float, float, float, float, GridProjection] | None = None
    for scale in scales:
        candidate = projection if scale == 1.0 else projection.scaled_about(scale, center_x, center_y)
        us, vs = estimates_under(candidate)
        du, cost_u = _best_offset_1d(us, weights, max_shift, shift_step)
        dv, cost_v = _best_offset_1d(vs, weights, max_shift, shift_step)
        cost = cost_u + cost_v
        if best is None or cost < best[0] - 1e-12:
            best = (cost, scale, du, dv, candidate)

    assert best is not None
    _cost, scale, du, dv, candidate = best
    refined = candidate.shifted(du, dv)
    us1, vs1 = estimates_under(refined)
    return RefineResult(
        projection=refined,
        shift=(du, dv),
        scale=scale,
        rms_before=rms_before,
        rms_after=_rms_to_grid(us1, vs1, weights),
        used=len(usable),
    )


def _wrap(values: np.ndarray) -> np.ndarray:
    return values - np.floor(values + 0.5)


def _best_offset_1d(
    values: np.ndarray, weights: np.ndarray, max_shift: float, step: float
) -> tuple[float, float]:

    def cost_of(d: float) -> float:
        return float(np.sum(weights * _wrap(values - d) ** 2))

    count = max(int(round(2 * max_shift / step)), 1)
    candidates = np.linspace(-max_shift, max_shift, count + 1)
    costs = [cost_of(float(d)) for d in candidates]
    d = float(candidates[int(np.argmin(costs))])

    for _ in range(5):
        leftover = _wrap(values - d)
        d += float(np.sum(weights * leftover) / np.sum(weights))
    d = min(max(d, -max_shift), max_shift)
    return d, cost_of(d)


def _rms_to_grid(us: np.ndarray, vs: np.ndarray, weights: np.ndarray) -> float:
    squared = _wrap(us) ** 2 + _wrap(vs) ** 2
    return float(math.sqrt(np.sum(weights * squared) / np.sum(weights)))
