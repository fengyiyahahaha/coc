from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from coc_vision.geometry.projection import GridProjection
from coc_vision.paths import data_dir
from coc_vision.geometry.snap import AnchorRule
from coc_vision.schema import BUILDINGS, GRID_SIZE, Detection, building_size

_DATA_DIR = data_dir()
DEFAULT_ANCHOR_FILE = _DATA_DIR / "anchors_findthisbase.json"
ANCHOR_FILES = [_DATA_DIR / "anchors_th19.json", DEFAULT_ANCHOR_FILE]


RISING = "revenge_tower"
SUNK = 0.85
SUNK_HEIGHT = 5.9


@dataclass(frozen=True)
class AnchorTable:

    ratio: float
    e: dict[str, float]
    k: dict[str, float]
    width: dict[str, float]
    top: dict[str, float] = field(default_factory=dict)
    town_hall: int | None = None

    def reference(self, det: Detection) -> tuple[float, float, float]:
        e, k = self.offsets(det.cls)
        if det.cls in self.top and not self.is_sunk(det.cls, det.x2 - det.x1, det.y2 - det.y1):
            return (det.y1 + det.y2) / 2, e, (k + self.top[det.cls]) / 2
        return det.y2, e, k

    def is_sunk(self, cls: str, width, height):
        if cls != RISING or cls not in self.top or cls not in self.width:
            return np.zeros(np.shape(height), bool) if np.ndim(height) else False
        usual = (self.k[cls] - self.top[cls]) * self.ratio / self.width[cls]
        return height < SUNK * usual * width

    def offsets(self, cls: str) -> tuple[float, float]:
        if cls in self.k:
            return (self.e.get(cls, 0.0), self.k[cls])
        return (0.0, float(building_size(cls)))


def load_anchor_table(path: str | Path = DEFAULT_ANCHOR_FILE) -> AnchorTable:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    classes = raw["classes"]
    return AnchorTable(
        ratio=float(raw["ratio"]),
        e={c: float(v["e"]) for c, v in classes.items()},
        k={c: float(v["k"]) for c, v in classes.items()},
        width={c: float(v["width"]) for c, v in classes.items() if "width" in v},
        top={c: float(v["top"]) for c, v in classes.items() if "top" in v},
        town_hall=raw.get("town_hall"),
    )


def anchor_table_for(names: Iterable[str]) -> AnchorTable:
    names = set(names)
    tables = [load_anchor_table(path) for path in ANCHOR_FILES if path.is_file()]
    for table in tables:
        if names <= set(table.k):
            return table
    return max(tables, key=lambda t: len(names & set(t.k)))


class MeasuredAnchor(AnchorRule):

    def __init__(self, table: AnchorTable) -> None:
        super().__init__(
            name="measured",
            box_fx=0.5,
            box_fy=1.0,
            tile_a=0.5,
            tile_b=0.5,
            description="框的参考点（19 本是正中间，13 本是底边中点）减去每类建筑实测的偏移 = 占地中心",
        )
        object.__setattr__(self, "table", table)

    def estimate(self, det: Detection, n: int, projection: GridProjection) -> tuple[float, float]:
        m = projection.matrix
        half_w, half_h = float(m[0, 0]), float(m[1, 0])
        y, e, k = self.table.reference(det)
        cx = (det.x1 + det.x2) / 2 - e * half_w
        cy = y - k * half_h
        u, v = projection.pixel_to_tile(cx, cy)
        return (u - n / 2, v - n / 2)


def standard_box(
    cls: str, tx: float, ty: float, size: int, projection: GridProjection, table: AnchorTable, conf: float = 1.0
) -> Detection:
    if cls not in table.top or cls not in table.width:
        raise KeyError(f"锚点表里没有 {cls} 的标准框（要有 width 和 top）")
    m = projection.matrix
    half_w, half_h = float(m[0, 0]), float(m[1, 0])
    cx, cy = projection.tile_to_pixel(tx + size / 2, ty + size / 2)
    e, k, w = table.e[cls], table.k[cls], table.width[cls]
    return Detection(
        cls=cls,
        x1=float(cx) + (e - w / 2) * half_w,
        y1=float(cy) + table.top[cls] * half_h,
        x2=float(cx) + (e + w / 2) * half_w,
        y2=float(cy) + k * half_h,
        conf=conf,
    )


def nearest_lattice(X: np.ndarray, Y: np.ndarray, parity: np.ndarray):
    rx, ry = np.round(X), np.round(Y)
    dx, dy = X - rx, Y - ry
    wrong = ((rx + ry) % 2) != parity
    move_x = wrong & (np.abs(dx) >= np.abs(dy))
    move_y = wrong & ~move_x
    rx = rx + move_x * np.where(dx >= 0, 1.0, -1.0)
    ry = ry + move_y * np.where(dy >= 0, 1.0, -1.0)
    return X - rx, Y - ry, rx, ry


def _tile_cost(dX: np.ndarray, dY: np.ndarray) -> np.ndarray:
    return ((dX + dY) / 2) ** 2 + ((dY - dX) / 2) ** 2


@dataclass
class GridFit:

    projection: GridProjection
    half_w: float
    half_h: float
    rms: float
    used: int

    @property
    def reliable(self) -> bool:
        return self.used >= 10 and self.rms < (0.18 if self.used >= 40 else 0.14)


def estimate_half_w(detections: Sequence[Detection], table: AnchorTable) -> float | None:
    ratios = [
        (d.x2 - d.x1) / table.width[d.cls]
        for d in detections
        if d.cls in table.width and table.width[d.cls] > 0
    ]
    if not ratios:
        return None
    return float(np.median(ratios))


def fit_grid(
    detections: Sequence[Detection],
    table: AnchorTable | None = None,
    half_w_range: tuple[float, float] | None = None,
    scale_step: float = 0.0025,
) -> GridFit:
    dets = [d for d in detections if d.cls in BUILDINGS]
    if table is None:
        table = anchor_table_for({d.cls for d in dets})
    if len(dets) < 3:
        raise ValueError("检测框太少（少于 3 个），没法拟合网格")

    cx = np.array([(d.x1 + d.x2) / 2 for d in dets])
    yb, e_rel, k_rel = np.array([table.reference(d) for d in dets]).T
    parity = np.array([building_size(d.cls) % 2 for d in dets])
    weight = np.array([max(d.conf, 0.05) for d in dets])

    if half_w_range is None:
        guess = estimate_half_w(dets, table)
        half_w_range = (guess * 0.85, guess * 1.15) if guess else (8.0, 45.0)
    lo, hi = half_w_range
    steps = max(1, int(np.ceil(np.log(hi / lo) / np.log(1 + scale_step))))
    candidates = lo * (1 + scale_step) ** np.arange(steps + 1)

    best: tuple[float, float, float, float] | None = None
    for a in candidates:
        b = a * table.ratio
        px = cx - e_rel * a
        py = yb - k_rel * b
        oxs = np.arange(0.0, 2 * a, 1.0)
        oys = np.arange(0.0, 2 * b, 1.0)
        X = (px[None, None, :] - oxs[:, None, None]) / a
        Y = (py[None, None, :] - oys[None, :, None]) / b
        dX, dY, _, _ = nearest_lattice(X, Y, parity[None, None, :])
        cost = (_tile_cost(dX, dY) * weight).sum(-1) / weight.sum()
        i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
        if best is None or cost[i, j] < best[0]:
            best = (float(cost[i, j]), float(a), float(oxs[i]), float(oys[j]))

    _, a, ox, oy = best
    b = a * table.ratio
    px = cx - e_rel * a
    py = yb - k_rel * b
    fine: tuple[float, float, float] | None = None
    for ddx in np.arange(-1.0, 1.01, 0.25):
        for ddy in np.arange(-1.0, 1.01, 0.25):
            dX, dY, _, _ = nearest_lattice((px - ox - ddx) / a, (py - oy - ddy) / b, parity)
            c = float((_tile_cost(dX, dY) * weight).sum() / weight.sum())
            if fine is None or c < fine[0]:
                fine = (c, ox + ddx, oy + ddy)
    cost, ox, oy = fine

    return GridFit(
        projection=GridProjection.from_scale(ox, oy, a, b),
        half_w=a,
        half_h=b,
        rms=float(np.sqrt(cost / 2)),
        used=len(dets),
    )


def shift_origin(projection: GridProjection, su: int, sv: int) -> GridProjection:
    m = projection.matrix
    a, b = float(m[0, 0]), float(m[1, 0])
    ox, oy = float(m[0, 2]), float(m[1, 2])
    return GridProjection.from_scale(ox - (su - sv) * a, oy - (su + sv) * b, a, b)


SURE = 0.6
Shift = tuple[int, int]


def place_in_map(
    projection: GridProjection,
    detections: Sequence[Detection],
    table: AnchorTable | None = None,
    map_center: tuple[float, float] | None = None,
    narrow: Callable[[GridProjection, list[tuple[int, int, int]], list[Shift]], list[Shift]] | None = None,
) -> tuple[GridProjection, int]:
    if table is None:
        table = anchor_table_for({d.cls for d in detections})
    rule = MeasuredAnchor(table)
    dets = [d for d in detections if d.cls in BUILDINGS]
    if not dets:
        return projection, 1
    sure = [d for d in dets if d.conf >= SURE]
    if len(sure) >= 3:
        dets = sure
    size = np.array([building_size(d.cls) for d in dets])
    place = np.array([rule.estimate(d, int(n), projection) for d, n in zip(dets, size)])
    place = np.round(place).astype(int)

    options, inside = [], []
    for axis in (0, 1):
        low, high = place[:, axis], place[:, axis] + size
        shifts = np.arange(-high.max(), GRID_SIZE - low.min() + 1)
        options.append(shifts)
        inside.append((low + shifts[:, None] >= 0) & (high + shifts[:, None] <= GRID_SIZE))
    count = inside[0].astype(int) @ inside[1].T.astype(int)
    shifts = [(int(options[0][i]), int(options[1][j])) for i, j in np.argwhere(count == count.max())]

    def in_map(shift: Shift) -> np.ndarray:
        return ((place + shift >= 0) & (place + shift + size[:, None] <= GRID_SIZE)).all(1)

    def off_center(shift: Shift) -> float:
        center = np.array(map_center)
        if map_center is None:
            keep = in_map(shift)
            center = (place[keep].min(0) + (place[keep] + size[keep, None]).max(0)) / 2
        return float(np.abs(center + shift - GRID_SIZE / 2).sum())

    best = min(shifts, key=off_center)
    if narrow is not None and len(shifts) > 1:
        keep = in_map(best)
        buildings = [(int(x), int(y), int(n)) for (x, y), n in zip(place[keep] + best, size[keep])]
        left = narrow(shift_origin(projection, *best), buildings, [(u - best[0], v - best[1]) for u, v in shifts])
        shifts = [(u + best[0], v + best[1]) for u, v in left]
        best = min(shifts, key=off_center)
    return shift_origin(projection, *best), len(shifts)


def center_in_map(
    projection: GridProjection, detections: Sequence[Detection], table: AnchorTable | None = None
) -> GridProjection:
    return place_in_map(projection, detections, table)[0]
