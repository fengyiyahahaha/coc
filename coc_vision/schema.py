from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from coc_vision.paths import data_dir

GRID_SIZE = 44

EMPTY = -1
WALL = -2

_DATA_DIR = data_dir()


def _load_buildings() -> dict[str, dict[str, Any]]:
    with open(_DATA_DIR / "buildings.json", encoding="utf-8") as f:
        raw = json.load(f)
    return {row["id"]: row for row in raw["buildings"]}


BUILDINGS: dict[str, dict[str, Any]] = _load_buildings()


def building_size(building_type: str) -> int:
    return int(BUILDINGS[building_type]["size"])


@dataclass
class Building:

    type: str
    tx: int
    ty: int
    level: int | None = None
    confidence: float | None = None

    @property
    def size(self) -> int:
        return building_size(self.type)

    def tiles(self) -> list[tuple[int, int]]:
        n = self.size
        return [(self.tx + dx, self.ty + dy) for dy in range(n) for dx in range(n)]

    def center(self) -> tuple[float, float]:
        n = self.size
        return (self.tx + n / 2, self.ty + n / 2)


@dataclass
class Detection:

    cls: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0


@dataclass
class Layout:

    buildings: list[Building] = field(default_factory=list)
    walls: list[tuple[int, int]] = field(default_factory=list)
    town_hall_level: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        problems: list[str] = []
        owner: dict[tuple[int, int], str] = {}

        for i, b in enumerate(self.buildings):
            name = f"建筑#{i}({b.type}@{b.tx},{b.ty})"
            if b.type not in BUILDINGS:
                problems.append(f"{name}: 不认识的建筑类型")
                continue
            for tile in b.tiles():
                x, y = tile
                if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
                    problems.append(f"{name}: 格子 {tile} 超出地图")
                elif tile in owner:
                    problems.append(f"{name}: 格子 {tile} 和 {owner[tile]} 重叠")
                else:
                    owner[tile] = name

        for wall in self.walls:
            tile = (int(wall[0]), int(wall[1]))
            x, y = tile
            if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
                problems.append(f"城墙 {tile}: 超出地图")
            elif tile in owner:
                problems.append(f"城墙 {tile}: 和 {owner[tile]} 重叠")
            else:
                owner[tile] = f"城墙{tile}"

        return problems

    def occupancy(self) -> np.ndarray:
        grid = np.full((GRID_SIZE, GRID_SIZE), EMPTY, dtype=np.int32)
        for i, b in enumerate(self.buildings):
            if b.type not in BUILDINGS:
                continue
            for x, y in b.tiles():
                if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
                    grid[y, x] = i
        for wx, wy in self.walls:
            if 0 <= wx < GRID_SIZE and 0 <= wy < GRID_SIZE:
                grid[wy, wx] = WALL
        return grid

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "grid_size": GRID_SIZE,
            "town_hall_level": self.town_hall_level,
            "buildings": [
                {
                    "type": b.type,
                    "tx": b.tx,
                    "ty": b.ty,
                    "level": b.level,
                    "confidence": b.confidence,
                }
                for b in self.buildings
            ],
            "walls": [[int(x), int(y)] for x, y in self.walls],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Layout":
        buildings = [
            Building(
                type=item["type"],
                tx=int(item["tx"]),
                ty=int(item["ty"]),
                level=item.get("level"),
                confidence=item.get("confidence"),
            )
            for item in data.get("buildings", [])
        ]
        walls = [(int(w[0]), int(w[1])) for w in data.get("walls", [])]
        return cls(
            buildings=buildings,
            walls=walls,
            town_hall_level=data.get("town_hall_level"),
            meta=dict(data.get("meta", {})),
        )


def load_layout(path: str | Path) -> Layout:
    with open(path, encoding="utf-8") as f:
        return Layout.from_dict(json.load(f))


def save_layout(layout: Layout, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(layout.to_dict(), f, ensure_ascii=False, indent=2)
