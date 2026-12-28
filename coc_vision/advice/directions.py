from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from coc_vision.advice.coverage import CoverageResult, DefenseCoverage
from coc_vision.schema import BUILDINGS, EMPTY, GRID_SIZE, Layout

PATH_WEIGHT = 0.3
CONTACT_WEIGHT = 0.7


@dataclass(frozen=True)
class Side:

    key: str
    edge_zh: str
    screen_zh: str
    screen_en: str


SIDES: tuple[Side, ...] = (
    Side("tx_min", "tx 最小的边", "左上", "upper-left"),
    Side("tx_max", "tx 最大的边", "右下", "lower-right"),
    Side("ty_min", "ty 最小的边", "右上", "upper-right"),
    Side("ty_max", "ty 最大的边", "左下", "lower-left"),
)

MODE_NAMES = {"ground": "对地", "air": "对空"}


def lines_from_side(side_key: str) -> list[list[tuple[int, int]]]:
    forward = list(range(GRID_SIZE))
    backward = forward[::-1]

    if side_key == "tx_min":
        return [[(tx, ty) for tx in forward] for ty in forward]
    if side_key == "tx_max":
        return [[(tx, ty) for tx in backward] for ty in forward]
    if side_key == "ty_min":
        return [[(tx, ty) for ty in forward] for tx in forward]
    if side_key == "ty_max":
        return [[(tx, ty) for ty in backward] for tx in forward]
    raise ValueError(f"不认识的边: {side_key!r}，只能是 tx_min / tx_max / ty_min / ty_max")


def blocked_mask(layout: Layout, mode: str) -> np.ndarray:
    occupancy = layout.occupancy()
    if mode == "ground":
        return occupancy != EMPTY
    if mode == "air":
        return occupancy >= 0
    raise ValueError(f"不认识的模式: {mode!r}，只能是 'ground' 或 'air'")


def walk_line(
    cells: list[tuple[int, int]], blocked: np.ndarray
) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    path: list[tuple[int, int]] = []
    for tx, ty in cells:
        if blocked[ty, tx]:
            return path, (tx, ty)
        path.append((tx, ty))
    return path, None


@dataclass
class SideScore:

    side: Side
    mode: str
    score: float
    lines_hit: int
    path_mean: float
    contact_mean: float
    contact_max: float
    defenders: dict[str, int] = field(default_factory=dict)
    explanation: str = ""


def score_side(
    side: Side,
    cover: np.ndarray,
    blocked: np.ndarray,
    defenses: list[DefenseCoverage],
    mode: str,
) -> SideScore:
    line_scores: list[float] = []
    path_values: list[float] = []
    contact_values: list[float] = []
    contact_cells: list[tuple[int, int]] = []

    for cells in lines_from_side(side.key):
        path, hit = walk_line(cells, blocked)
        if hit is None:
            continue

        contact_tx, contact_ty = path[-1] if path else hit
        contact_value = float(cover[contact_ty, contact_tx])

        if path:
            path_value = sum(float(cover[ty, tx]) for tx, ty in path) / len(path)
        else:
            path_value = contact_value

        line_scores.append(PATH_WEIGHT * path_value + CONTACT_WEIGHT * contact_value)
        path_values.append(path_value)
        contact_values.append(contact_value)
        contact_cells.append((contact_tx, contact_ty))

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    defenders: dict[str, int] = {}
    for defense in defenses:
        if any(defense.mask[ty, tx] for tx, ty in contact_cells):
            defenders[defense.type] = defenders.get(defense.type, 0) + 1

    result = SideScore(
        side=side,
        mode=mode,
        score=mean(line_scores),
        lines_hit=len(line_scores),
        path_mean=mean(path_values),
        contact_mean=mean(contact_values),
        contact_max=max(contact_values) if contact_values else 0.0,
        defenders=defenders,
    )
    result.explanation = _explain(result)
    return result


def _explain(s: SideScore) -> str:
    obstacle = "建筑或城墙" if s.mode == "ground" else "建筑"
    if s.lines_hit == 0:
        return f"从这一侧笔直往里走的 {GRID_SIZE} 条进攻线都没有碰到{obstacle}，没有可评估的目标。"

    text = (
        f"{GRID_SIZE} 条进攻线里有 {s.lines_hit} 条会碰到{obstacle}；"
        f"接敌处平均被 {s.contact_mean:.1f} 个防御覆盖（最多 {s.contact_max:g} 个），"
        f"途中平均 {s.path_mean:.1f} 个。"
    )
    if s.defenders:
        ordered = sorted(s.defenders.items(), key=lambda item: (-item[1], item[0]))
        names = "、".join(
            f"{BUILDINGS.get(t, {}).get('name_zh', t)}×{count}" for t, count in ordered
        )
        text += f"能打到这一侧接敌处的防御：{names}。"
    else:
        text += "没有任何防御能打到这一侧的接敌处。"
    return text


def rank_directions(
    layout: Layout,
    coverage: CoverageResult,
    mode: str = "ground",
    weighted: bool = False,
) -> list[SideScore]:
    if mode == "ground":
        cover = coverage.ground_weighted if weighted else coverage.ground
        defenses = [d for d in coverage.defenses if d.targets_ground]
    elif mode == "air":
        cover = coverage.air_weighted if weighted else coverage.air
        defenses = [d for d in coverage.defenses if d.targets_air]
    else:
        raise ValueError(f"不认识的模式: {mode!r}，只能是 'ground' 或 'air'")

    blocked = blocked_mask(layout, mode)
    scores = [score_side(side, cover, blocked, defenses, mode) for side in SIDES]
    return sorted(scores, key=lambda s: s.score)


def format_ranking(scores: list[SideScore]) -> str:
    if not scores:
        return "（没有评分结果）"
    mode_name = MODE_NAMES.get(scores[0].mode, scores[0].mode)
    lines = [f"== {mode_name}进攻方向排名（危险分越低越薄弱，排第 1 的是建议方向）=="]
    for rank, s in enumerate(scores, start=1):
        lines.append(f"{rank}. 屏幕{s.side.screen_zh}（{s.side.edge_zh}）  危险分 {s.score:.2f}")
        lines.append(f"   {s.explanation}")
    return "\n".join(lines)
