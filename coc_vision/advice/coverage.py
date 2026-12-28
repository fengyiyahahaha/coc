from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from coc_vision.paths import data_dir
from coc_vision.schema import BUILDINGS, GRID_SIZE, Layout, load_layout

DEFAULT_RANGES_PATH = data_dir() / "defense_ranges.csv"

REQUIRED_COLUMNS = ("id", "range_min", "range_max", "targets_ground", "targets_air")

DEFAULT_WEIGHT = 1.0
DEFENSE_WEIGHTS: dict[str, float] = {
    "inferno_tower": 2.0,
    "eagle_artillery": 2.0,
    "scattershot": 2.0,
    "x_bow": 1.5,
    "air_defense": 1.5,
    "air_sweeper": 0.5,
}




@dataclass(frozen=True)
class DefenseRange:

    id: str
    range_min: float
    range_max: float
    targets_ground: bool
    targets_air: bool
    source_url: str = ""
    verified: bool = False


def _parse_flag(text: str, column: str, line_no: int, path: Path) -> bool:
    text = text.strip()
    if text == "1":
        return True
    if text == "0":
        return False
    raise ValueError(f"{path} 第 {line_no} 行: {column} 只能写 0 或 1，实际是 {text!r}")


def _parse_number(text: str, column: str, line_no: int, path: Path) -> float:
    try:
        value = float(text.strip())
    except ValueError:
        raise ValueError(
            f"{path} 第 {line_no} 行: {column} 应该是数字，实际是 {text!r}"
        ) from None
    if value < 0:
        raise ValueError(f"{path} 第 {line_no} 行: {column} 不能是负数（{value}）")
    return value


def load_defense_ranges(path: str | Path | None = None) -> dict[str, DefenseRange]:
    path = Path(path) if path is not None else DEFAULT_RANGES_PATH

    with open(path, encoding="utf-8-sig", newline="") as f:
        raw_lines = f.read().splitlines()

    kept: list[tuple[int, str]] = []
    for line_no, text in enumerate(raw_lines, start=1):
        stripped = text.strip()
        if not stripped or stripped.startswith("#"):
            continue
        kept.append((line_no, text))

    if not kept:
        raise ValueError(f"{path}: 文件里没有表头")

    rows = list(csv.reader([text for _, text in kept]))
    header = [name.strip() for name in rows[0]]
    missing = [name for name in REQUIRED_COLUMNS if name not in header]
    if missing:
        raise ValueError(f"{path}: 表头缺少这些列: {', '.join(missing)}")

    col = {name: header.index(name) for name in header}

    def cell(row: list[str], name: str) -> str:
        i = col.get(name)
        if i is None or i >= len(row):
            return ""
        return row[i]

    ranges: dict[str, DefenseRange] = {}
    for (line_no, _), row in zip(kept[1:], rows[1:]):
        building_id = cell(row, "id").strip()
        if not building_id:
            raise ValueError(f"{path} 第 {line_no} 行: id 是空的")
        if building_id in ranges:
            raise ValueError(f"{path} 第 {line_no} 行: {building_id} 重复出现")

        range_min = _parse_number(cell(row, "range_min"), "range_min", line_no, path)
        range_max = _parse_number(cell(row, "range_max"), "range_max", line_no, path)
        if range_min > range_max:
            raise ValueError(
                f"{path} 第 {line_no} 行: range_min({range_min}) 比 range_max({range_max}) 还大"
            )

        verified_text = cell(row, "verified").strip()
        ranges[building_id] = DefenseRange(
            id=building_id,
            range_min=range_min,
            range_max=range_max,
            targets_ground=_parse_flag(cell(row, "targets_ground"), "targets_ground", line_no, path),
            targets_air=_parse_flag(cell(row, "targets_air"), "targets_air", line_no, path),
            source_url=cell(row, "source_url").strip(),
            verified=_parse_flag(verified_text, "verified", line_no, path) if verified_text else False,
        )
    return ranges


def check_ranges_table(ranges: dict[str, DefenseRange]) -> list[str]:
    notes: list[str] = []

    absent = [
        building_id
        for building_id, row in BUILDINGS.items()
        if row.get("category") == "defense" and building_id not in ranges
    ]
    if absent:
        notes.append("射程表里缺少这些防御建筑: " + ", ".join(absent))

    unknown = [building_id for building_id in ranges if building_id not in BUILDINGS]
    if unknown:
        notes.append("射程表里有建筑表不认识的 id（会被忽略）: " + ", ".join(unknown))

    unverified = [r.id for r in ranges.values() if not r.verified]
    if unverified:
        notes.append(
            f"射程表共 {len(ranges)} 行，其中 {len(unverified)} 行未核对（verified=0），"
            "这些数值可能是占位值，结果只能用来演示流程"
        )
    return notes




def range_mask(
    center_u: float, center_v: float, range_min: float, range_max: float
) -> np.ndarray:
    centers = np.arange(GRID_SIZE) + 0.5

    du = centers[np.newaxis, :] - center_u
    dv = centers[:, np.newaxis] - center_v

    dist2 = du * du + dv * dv

    eps = 1e-9
    return (dist2 >= range_min * range_min - eps) & (dist2 <= range_max * range_max + eps)


@dataclass
class DefenseCoverage:

    index: int
    type: str
    mask: np.ndarray
    targets_ground: bool
    targets_air: bool
    weight: float


@dataclass
class CoverageResult:

    ground: np.ndarray
    air: np.ndarray
    ground_weighted: np.ndarray
    air_weighted: np.ndarray
    defenses: list[DefenseCoverage] = field(default_factory=list)
    missing_types: list[str] = field(default_factory=list)
    unverified_types: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def compute_coverage(
    layout: Layout,
    ranges: dict[str, DefenseRange],
    weights: dict[str, float] | None = None,
) -> CoverageResult:
    if weights is None:
        weights = DEFENSE_WEIGHTS

    shape = (GRID_SIZE, GRID_SIZE)
    result = CoverageResult(
        ground=np.zeros(shape, dtype=np.int32),
        air=np.zeros(shape, dtype=np.int32),
        ground_weighted=np.zeros(shape, dtype=np.float64),
        air_weighted=np.zeros(shape, dtype=np.float64),
    )

    for index, building in enumerate(layout.buildings):
        if building.type not in BUILDINGS:
            result.warnings.append(
                f"建筑#{index}({building.type}@{building.tx},{building.ty}): "
                "建筑表里没有这种建筑，已跳过"
            )
            continue

        entry = ranges.get(building.type)
        if entry is None:
            if BUILDINGS[building.type].get("category") == "defense":
                if building.type not in result.missing_types:
                    result.missing_types.append(building.type)
            continue

        center_u, center_v = building.center()
        mask = range_mask(center_u, center_v, entry.range_min, entry.range_max)
        weight = float(weights.get(building.type, DEFAULT_WEIGHT))

        if entry.targets_ground:
            result.ground += mask
            result.ground_weighted += mask * weight
        if entry.targets_air:
            result.air += mask
            result.air_weighted += mask * weight

        result.defenses.append(
            DefenseCoverage(
                index=index,
                type=building.type,
                mask=mask,
                targets_ground=entry.targets_ground,
                targets_air=entry.targets_air,
                weight=weight,
            )
        )
        if not entry.verified and building.type not in result.unverified_types:
            result.unverified_types.append(building.type)

    if result.missing_types:
        names = ", ".join(
            f"{t}（{BUILDINGS[t].get('name_zh', t)}）" for t in result.missing_types
        )
        result.warnings.append(
            f"射程表里缺少这些防御建筑，它们没有被算进覆盖图: {names}"
        )
    if result.unverified_types:
        result.warnings.append(
            f"用到的 {len(result.unverified_types)} 种防御的射程未核对（verified=0），"
            "可能是占位值: " + ", ".join(result.unverified_types)
        )
    return result




def main(argv: list[str] | None = None) -> int:
    from coc_vision.advice.directions import format_ranking, rank_directions
    from coc_vision.advice.heatmap import render_heatmap, save_image

    parser = argparse.ArgumentParser(
        description="算防御覆盖图，画热力图，并给出建议的进攻方向（启发式，仅供参考）。"
    )
    parser.add_argument("layout", help="阵型 JSON 文件，如 data/examples/layout_example.json")
    parser.add_argument("out_dir", help="输出目录，如 outputs/advice/")
    parser.add_argument(
        "--ranges",
        default=str(DEFAULT_RANGES_PATH),
        help="射程表 CSV，默认用 data/defense_ranges.csv",
    )
    parser.add_argument("--cell", type=int, default=20, help="热力图里每格的边长（像素），默认 20")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    layout = load_layout(args.layout)
    ranges = load_defense_ranges(args.ranges)

    report: list[str] = []
    report.append(f"阵型文件: {args.layout}")
    report.append(f"射程表: {args.ranges}")

    notes = [f"阵型有问题: {p}" for p in layout.validate()]
    notes += check_ranges_table(ranges)
    coverage = compute_coverage(layout, ranges)
    notes += coverage.warnings
    if notes:
        report.append("")
        report.append("【提醒】")
        report.extend(f"  - {n}" for n in notes)

    report.append("")
    report.append(
        f"参与计算的防御建筑: {len(coverage.defenses)} 个；"
        f"对地覆盖数最大 {int(coverage.ground.max())}，对空覆盖数最大 {int(coverage.air.max())}"
    )

    vmax = max(int(coverage.ground.max()), int(coverage.air.max()), 1)

    note_zh = note_en = None
    if coverage.unverified_types or coverage.missing_types:
        note_zh = "注意：射程表里有未核对的占位值或缺项，本图只用于演示流程，不是真实射程。"
        note_en = "NOTE: range table has unverified placeholder values; demo only."

    out_dir = Path(args.out_dir)
    jobs = [
        ("coverage_ground.png", coverage.ground, "对地防御覆盖图", "Ground defense coverage"),
        ("coverage_air.png", coverage.air, "对空防御覆盖图", "Air defense coverage"),
    ]
    report.append("")
    for filename, cover, title_zh, title_en in jobs:
        image = render_heatmap(
            cover,
            layout,
            title=title_zh,
            title_en=title_en,
            cell=args.cell,
            vmax=vmax,
            note=note_zh,
            note_en=note_en,
            defense_types=set(ranges),
        )
        save_image(image, out_dir / filename)
        report.append(f"已生成热力图: {out_dir / filename}")

    for mode in ("ground", "air"):
        report.append("")
        report.append(format_ranking(rank_directions(layout, coverage, mode=mode)))

    report.append("")
    report.append(
        "说明：方向评分是启发式的粗略估计，没有考虑陷阱、援兵、英雄、城墙强度、兵种等，"
        "不代表真实对战结果。"
    )

    text = "\n".join(report)
    print(text)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "direction_ranking.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n排名文字已另存为: {out_dir / 'direction_ranking.txt'}")
    return 0


if __name__ == "__main__":
    from coc_vision.advice.coverage import main as _main

    raise SystemExit(_main())
