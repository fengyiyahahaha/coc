from __future__ import annotations

from typing import Sequence

import numpy as np

from coc_vision.schema import GRID_SIZE


class GridProjection:

    def __init__(self, matrix: Sequence[Sequence[float]] | np.ndarray) -> None:
        m = np.asarray(matrix, dtype=np.float64)
        if m.shape != (2, 3):
            raise ValueError(f"投影矩阵必须是 2 行 3 列，实际是 {m.shape}")

        det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
        if abs(det) < 1e-12:
            raise ValueError("投影矩阵退化：u、v 两个方向在屏幕上共线，无法反算")

        self._m = m
        self._inv = np.linalg.inv(m[:, :2])

    @classmethod
    def from_scale(
        cls, ox: float, oy: float, half_w: float, half_h: float
    ) -> "GridProjection":
        if half_w <= 0 or half_h <= 0:
            raise ValueError("half_w 和 half_h 必须是正数")
        matrix = [
            [half_w, -half_w, ox],
            [half_h, half_h, oy],
        ]
        return cls(matrix)

    @classmethod
    def from_points(
        cls,
        tile_points: Sequence[Sequence[float]],
        pixel_points: Sequence[Sequence[float]],
    ) -> "GridProjection":
        tiles = np.asarray(tile_points, dtype=np.float64)
        pixels = np.asarray(pixel_points, dtype=np.float64)
        if tiles.ndim != 2 or tiles.shape[1] != 2 or pixels.shape != tiles.shape:
            raise ValueError("tile_points 和 pixel_points 必须都是 N 行 2 列，且行数相同")
        if len(tiles) < 3:
            raise ValueError("至少需要 3 组对应点")

        design = np.column_stack([tiles, np.ones(len(tiles))])
        solution, _residuals, rank, _sv = np.linalg.lstsq(design, pixels, rcond=None)
        if rank < 3:
            raise ValueError("对应点共线（或重复），无法确定投影")
        return cls(solution.T)

    @property
    def matrix(self) -> np.ndarray:
        return self._m.copy()

    def tile_to_pixel(self, u, v):
        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        m = self._m
        x = m[0, 0] * u_arr + m[0, 1] * v_arr + m[0, 2]
        y = m[1, 0] * u_arr + m[1, 1] * v_arr + m[1, 2]
        return _unwrap(x), _unwrap(y)

    def pixel_to_tile(self, x, y):
        dx = np.asarray(x, dtype=np.float64) - self._m[0, 2]
        dy = np.asarray(y, dtype=np.float64) - self._m[1, 2]
        inv = self._inv
        u = inv[0, 0] * dx + inv[0, 1] * dy
        v = inv[1, 0] * dx + inv[1, 1] * dy
        return _unwrap(u), _unwrap(v)

    def map_corners(self, grid_size: int = GRID_SIZE) -> list[tuple[float, float]]:
        return self.footprint_polygon(0, 0, grid_size)

    def footprint_polygon(self, tx: float, ty: float, n: float) -> list[tuple[float, float]]:
        grid_points = [(tx, ty), (tx + n, ty), (tx + n, ty + n), (tx, ty + n)]
        return [self.tile_to_pixel(u, v) for u, v in grid_points]

    def shifted(self, du: float, dv: float) -> "GridProjection":
        m = self._m.copy()
        m[:, 2] += m[:, 0] * du + m[:, 1] * dv
        return GridProjection(m)

    def scaled_about(self, factor: float, px: float, py: float) -> "GridProjection":
        if factor <= 0:
            raise ValueError("缩放倍数必须是正数")
        m = self._m.copy()
        m[:, :2] *= factor
        m[0, 2] = px + (m[0, 2] - px) * factor
        m[1, 2] = py + (m[1, 2] - py) * factor
        return GridProjection(m)

    def __repr__(self) -> str:
        m = self._m
        return (
            "GridProjection([[%.4f, %.4f, %.2f], [%.4f, %.4f, %.2f]])"
            % (m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2])
        )


def _unwrap(value: np.ndarray):
    if value.ndim == 0:
        return float(value)
    return value
