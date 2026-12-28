from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from coc_vision.detect.onnx_io import LetterboxInfo
from coc_vision.geometry.gridfit import RISING, AnchorTable, standard_box
from coc_vision.geometry.projection import GridProjection
from coc_vision.schema import GRID_SIZE, Detection, building_size

Frame = tuple[int, int, int, int]

LOW = 0.001
FLOOR = 0.03
FAR = 0.8
SPREAD = 0.45
EDGE = 0.3
HANGING = 0.1
TESLA = 0.5


@dataclass
class RawBoxes:

    cls: np.ndarray
    conf: np.ndarray
    boxes: np.ndarray


def raw_boxes(output: np.ndarray, info: LetterboxInfo, offset: tuple[float, float] = (0, 0), low: float = LOW) -> RawBoxes:
    data = np.asarray(output, dtype=np.float32)
    data = (data[0] if data.ndim == 3 else data).T
    rows, cls = np.nonzero(data[:, 4:] >= low)
    x, y, w, h = data[rows, :4].T
    left, top = info.crop_x + offset[0], offset[1]
    boxes = np.stack([
        (x - w / 2 - info.pad_x) / info.scale + left, (y - h / 2 - info.pad_y) / info.scale + top,
        (x + w / 2 - info.pad_x) / info.scale + left, (y + h / 2 - info.pad_y) / info.scale + top,
    ], axis=1)
    return RawBoxes(cls, data[rows, 4 + cls], boxes)


def join(looks: Sequence[RawBoxes]) -> RawBoxes:
    return RawBoxes(*(np.concatenate([getattr(r, name) for r in looks]) for name in ("cls", "conf", "boxes")))


def cut_by_edge(boxes: np.ndarray, frame: Frame, margin: float) -> np.ndarray:
    left, top, right, bottom = frame
    return np.stack([boxes[:, 0] <= left + margin, boxes[:, 1] <= top + margin,
                     boxes[:, 2] >= right - margin, boxes[:, 3] >= bottom - margin], 1)


def places_of(raw: RawBoxes, names: Sequence[str], projection: GridProjection, table: AnchorTable,
              frame: Frame | None = None) -> tuple[np.ndarray, np.ndarray]:
    size = np.array([building_size(c) for c in names])
    e, bottom = np.array([table.offsets(c) for c in names], dtype=float).T
    top = np.array([table.top.get(c, np.nan) for c in names], dtype=float)
    width = np.array([table.width.get(c, 2 * n) for c, n in zip(names, size)], dtype=float)
    m = projection.matrix
    half_w, half_h = float(m[0, 0]), float(m[1, 0])
    cls = raw.cls
    x1, x2 = ((raw.boxes[:, i] - float(m[0, 2])) / half_w for i in (0, 2))
    y1, y2 = ((raw.boxes[:, i] - float(m[1, 2])) / half_h for i in (1, 3))
    by_left, by_right = x1 - (e - width / 2)[cls], x2 - (e + width / 2)[cls]
    by_top, by_bottom = y1 - top[cls], y2 - bottom[cls]
    x = (by_left + by_right) / 2
    sunk = np.zeros(len(cls), bool)
    for i in np.unique(cls):
        rows = cls == i
        sunk[rows] = table.is_sunk(names[i], *(raw.boxes[rows, 2:] - raw.boxes[rows, :2]).T)
    y = np.where(np.isnan(by_top) | sunk, by_bottom, (by_top + by_bottom) / 2)
    if frame is not None and len(cls):
        cut = cut_by_edge(raw.boxes, frame, EDGE * half_h)
        x = np.where(cut[:, 0] & ~cut[:, 2], by_right, np.where(cut[:, 2] & ~cut[:, 0], by_left, x))
        y = np.where(cut[:, 1] & ~cut[:, 3], by_bottom, np.where(cut[:, 3] & ~cut[:, 1] & ~np.isnan(by_top), by_top, y))
    return (x + y) / 2 - size[cls] / 2, (y - x) / 2 - size[cls] / 2


def tile_evidence(raw: RawBoxes, names: Sequence[str], projection: GridProjection, table: AnchorTable,
                  frame: Frame | None = None) -> np.ndarray:
    cls = raw.cls
    s = np.array([building_size(c) for c in names])[cls]
    u, v = places_of(raw, names, projection, table, frame)
    out = np.zeros((len(names), GRID_SIZE, GRID_SIZE), np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            tx, ty = np.floor(u).astype(int) + dx, np.floor(v).astype(int) + dy
            far = np.maximum(np.abs(u - tx), np.abs(v - ty))
            ok = (far < FAR) & (tx >= 0) & (ty >= 0) & (tx + s <= GRID_SIZE) & (ty + s <= GRID_SIZE)
            np.maximum.at(out, (cls[ok], ty[ok], tx[ok]), raw.conf[ok] * np.exp(-((far[ok] / SPREAD) ** 2)))
    return out


@dataclass(frozen=True)
class Pick:

    type: str
    tx: int
    ty: int
    conf: float
    how: str = "seen"


def middle_seen(pick, raw: RawBoxes, names: Sequence[str], projection: GridProjection, table: AnchorTable,
                frame: Frame) -> tuple[float, float, bool] | None:
    if pick.type not in names:
        return None
    rows = np.flatnonzero(raw.cls == list(names).index(pick.type))
    some = RawBoxes(raw.cls[rows], raw.conf[rows], raw.boxes[rows])
    u, v = places_of(some, names, projection, table)
    far = np.maximum(np.abs(u - pick.tx), np.abs(v - pick.ty))
    whole = ~cut_by_edge(some.boxes, frame, EDGE * float(projection.matrix[1, 0])).any(1)
    value = np.where((far < FAR) & whole, some.conf * np.exp(-((far / SPREAD) ** 2)), 0)
    if not len(value) or value.max() < FLOOR:
        return None
    x1, y1, x2, y2 = some.boxes[value.argmax()]
    return float(x1 + x2) / 2, float(y1 + y2) / 2, bool(table.is_sunk(RISING, x2 - x1, y2 - y1))


def sunk_at(x: float, y: float, raw: RawBoxes, names: Sequence[str], table: AnchorTable) -> bool:
    if RISING not in names:
        return False
    x1, y1, x2, y2 = raw.boxes.T
    here = (raw.cls == list(names).index(RISING)) & (x1 <= x) & (x <= x2) & (y1 <= y) & (y <= y2)
    if not here.any():
        return False
    x1, y1, x2, y2 = raw.boxes[int(np.argmax(np.where(here, raw.conf, -1)))]
    return bool(table.is_sunk(RISING, x2 - x1, y2 - y1))


def occupied_by(picks: Sequence[Pick]) -> np.ndarray:
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    for p in picks:
        n = building_size(p.type)
        grid[p.ty : p.ty + n, p.tx : p.tx + n] = True
    return grid


def choose(evidence: np.ndarray, names: Sequence[str], limits: dict[str, int], floor: float = FLOOR) -> list[Pick]:
    c, ty, tx = np.nonzero(evidence >= floor)
    order = np.argsort(-evidence[c, ty, tx], kind="stable")
    taken = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    count: Counter[str] = Counter()
    picks = []
    for i in order:
        name, x, y = names[c[i]], int(tx[i]), int(ty[i])
        conf, n = float(evidence[c[i], y, x]), building_size(name)
        if count[name] >= limits.get(name, 10**6) or taken[y : y + n, x : x + n].any():
            continue
        if name == "hidden_tesla" and conf < TESLA and not count[name]:
            continue
        taken[y : y + n, x : x + n] = True
        count[name] += 1
        picks.append(Pick(name, x, y, conf))
    return picks


def cut_off(picks: Sequence[Pick], projection: GridProjection, table: AnchorTable, frame: Frame) -> list[Pick]:
    out = []
    for p, d in zip(picks, as_detections(picks, projection, table)):
        w, h = (d.x2 - d.x1) * HANGING, (d.y2 - d.y1) * HANGING
        if d.x1 < frame[0] - w or d.y1 < frame[1] - h or d.x2 > frame[2] + w or d.y2 > frame[3] + h:
            out.append(p)
    return out


def as_detections(picks: Sequence[Pick], projection: GridProjection, table: AnchorTable) -> list[Detection]:
    out = []
    for p in picks:
        n = building_size(p.type)
        if p.type in table.top and p.type in table.width:
            out.append(standard_box(p.type, p.tx, p.ty, n, projection, table, p.conf))
            continue
        (x1, _), (x2, _) = projection.tile_to_pixel(p.tx, p.ty + n), projection.tile_to_pixel(p.tx + n, p.ty)
        (_, y1), (_, y2) = projection.tile_to_pixel(p.tx, p.ty), projection.tile_to_pixel(p.tx + n, p.ty + n)
        out.append(Detection(p.type, *(float(v) for v in (x1, y1, x2, y2)), p.conf))
    return out
