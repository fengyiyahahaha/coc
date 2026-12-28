from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from coc_vision.geometry.projection import GridProjection
from coc_vision.schema import BUILDINGS, GRID_SIZE, Building, Detection, Layout, building_size


@dataclass(frozen=True)
class AnchorRule:

    name: str
    box_fx: float
    box_fy: float
    tile_a: float
    tile_b: float
    description: str = ""

    def anchor_pixel(self, det: Detection) -> tuple[float, float]:
        x = det.x1 + self.box_fx * (det.x2 - det.x1)
        y = det.y1 + self.box_fy * (det.y2 - det.y1)
        return (x, y)

    def estimate(
        self, det: Detection, n: int, projection: GridProjection
    ) -> tuple[float, float]:
        x, y = self.anchor_pixel(det)
        u, v = projection.pixel_to_tile(x, y)
        return (u - self.tile_a * n, v - self.tile_b * n)


BOTTOM_VERTEX = AnchorRule(
    name="bottom_vertex",
    box_fx=0.5,
    box_fy=1.0,
    tile_a=1.0,
    tile_b=1.0,
    description="框底边中点 = 占地最下方顶点 (tx+n, ty+n)",
)

BOX_CENTER = AnchorRule(
    name="box_center",
    box_fx=0.5,
    box_fy=0.5,
    tile_a=0.5,
    tile_b=0.5,
    description="框中心 = 占地中心 (tx+n/2, ty+n/2)",
)

ANCHOR_RULES: dict[str, AnchorRule] = {
    BOTTOM_VERTEX.name: BOTTOM_VERTEX,
    BOX_CENTER.name: BOX_CENTER,
}

DEFAULT_ANCHOR = BOTTOM_VERTEX


def get_anchor(anchor: AnchorRule | str | None) -> AnchorRule:
    if anchor is None:
        return DEFAULT_ANCHOR
    if isinstance(anchor, AnchorRule):
        return anchor
    if anchor in ANCHOR_RULES:
        return ANCHOR_RULES[anchor]
    raise ValueError(f"不认识的锚点规则 {anchor!r}，可选：{sorted(ANCHOR_RULES)}")


PLACED = "placed"
MOVED = "moved"
DROPPED = "dropped"


@dataclass
class SnapRecord:

    index: int
    detection: Detection
    status: str
    size: int | None = None
    estimate: tuple[float, float] | None = None
    rounded: tuple[int, int] | None = None
    final: tuple[int, int] | None = None
    moved_cells: float = 0.0
    residual: float | None = None
    reason: str = ""
    building_index: int | None = None


@dataclass
class SnapResult:

    layout: Layout
    records: list[SnapRecord] = field(default_factory=list)

    def count(self, status: str) -> int:
        return sum(1 for r in self.records if r.status == status)

    def report_lines(self) -> list[str]:
        lines = [
            "共 %d 个检测：直接放下 %d，挪动 %d，放弃 %d"
            % (len(self.records), self.count(PLACED), self.count(MOVED), self.count(DROPPED))
        ]
        for r in self.records:
            head = "#%d %s conf=%.2f" % (r.index, r.detection.cls, r.detection.conf)
            if r.status == PLACED:
                lines.append("%s -> %s 直接放下" % (head, r.final))
            elif r.status == MOVED:
                lines.append(
                    "%s -> %s 从 %s 挪了 %.2f 格（%s）"
                    % (head, r.final, r.rounded, r.moved_cells, r.reason)
                )
            else:
                lines.append("%s 放弃（%s）" % (head, r.reason))
        return lines


def round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def snap_detections(
    detections: Sequence[Detection],
    projection: GridProjection,
    anchor: AnchorRule | str | None = None,
    search_radius: int = 2,
    walls: Sequence[tuple[int, int]] = (),
) -> SnapResult:
    rule = get_anchor(anchor)
    if search_radius < 0:
        raise ValueError("search_radius 不能是负数")

    occupied = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    kept_walls: list[tuple[int, int]] = []
    for wall in walls:
        wx, wy = int(wall[0]), int(wall[1])
        if 0 <= wx < GRID_SIZE and 0 <= wy < GRID_SIZE and not occupied[wy, wx]:
            occupied[wy, wx] = True
            kept_walls.append((wx, wy))

    records: list[SnapRecord | None] = [None] * len(detections)
    buildings: list[Building] = []

    order = sorted(range(len(detections)), key=lambda i: (-detections[i].conf, i))

    for i in order:
        det = detections[i]

        if det.cls not in BUILDINGS:
            records[i] = SnapRecord(
                index=i, detection=det, status=DROPPED, reason="不认识的建筑类别"
            )
            continue

        n = building_size(det.cls)
        est_u, est_v = rule.estimate(det, n, projection)
        rounded = (round_half_up(est_u), round_half_up(est_v))

        final = _nearest_free_position(occupied, est_u, est_v, rounded, n, search_radius)

        if final is None:
            reason = (
                "附近 %d 格内没有空位（%s）"
                % (search_radius, _why_blocked(occupied, rounded[0], rounded[1], n))
            )
            records[i] = SnapRecord(
                index=i,
                detection=det,
                status=DROPPED,
                size=n,
                estimate=(est_u, est_v),
                rounded=rounded,
                reason=reason,
            )
            continue

        moved = math.hypot(final[0] - rounded[0], final[1] - rounded[1])
        record = SnapRecord(
            index=i,
            detection=det,
            status=PLACED if final == rounded else MOVED,
            size=n,
            estimate=(est_u, est_v),
            rounded=rounded,
            final=final,
            moved_cells=moved,
            residual=math.hypot(final[0] - est_u, final[1] - est_v),
            building_index=len(buildings),
        )
        if record.status == MOVED:
            record.reason = _why_blocked(occupied, rounded[0], rounded[1], n)
        records[i] = record

        occupied[final[1] : final[1] + n, final[0] : final[0] + n] = True
        buildings.append(
            Building(type=det.cls, tx=final[0], ty=final[1], level=None, confidence=float(det.conf))
        )

    done = [r for r in records if r is not None]
    layout = Layout(
        buildings=buildings,
        walls=kept_walls,
        town_hall_level=None,
        meta={
            "source": "snap",
            "anchor": rule.name,
            "search_radius": search_radius,
            "detections": len(detections),
            "dropped": sum(1 for r in done if r.status == DROPPED),
        },
    )
    return SnapResult(layout=layout, records=done)


def snap_to_layout(
    detections: Sequence[Detection],
    projection: GridProjection,
    **options,
) -> Layout:
    return snap_detections(detections, projection, **options).layout


def _fits(occupied: np.ndarray, tx: int, ty: int, n: int) -> bool:
    if tx < 0 or ty < 0 or tx + n > GRID_SIZE or ty + n > GRID_SIZE:
        return False
    return not occupied[ty : ty + n, tx : tx + n].any()


def _why_blocked(occupied: np.ndarray, tx: int, ty: int, n: int) -> str:
    if tx < 0 or ty < 0 or tx + n > GRID_SIZE or ty + n > GRID_SIZE:
        return "超出地图"
    if occupied[ty : ty + n, tx : tx + n].any():
        return "和已放下的建筑或城墙重叠"
    return "可以放"


def _nearest_free_position(
    occupied: np.ndarray,
    est_u: float,
    est_v: float,
    rounded: tuple[int, int],
    n: int,
    search_radius: int,
) -> tuple[int, int] | None:
    if _fits(occupied, rounded[0], rounded[1], n):
        return rounded

    candidates: list[tuple[float, int, int]] = []
    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            tx, ty = rounded[0] + dx, rounded[1] + dy
            distance = math.hypot(tx - est_u, ty - est_v)
            candidates.append((distance, ty, tx))
    candidates.sort()
    for _distance, ty, tx in candidates:
        if _fits(occupied, tx, ty, n):
            return (tx, ty)
    return None
