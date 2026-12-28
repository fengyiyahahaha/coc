from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from coc_vision.geometry.projection import GridProjection
from coc_vision.schema import GRID_SIZE

RATIO = 0.75
SAMPLES = 16
WINDOW, STEP = 11, 5
SIGNALS = ("line", "checker")
GOOD_RESIDUAL = 0.05


@dataclass(frozen=True)
class TileLock:

    projection: GridProjection
    signal: str
    residual: float
    shift: float


def fixed_view(ox: float, oy: float, half_w: float) -> GridProjection:
    return GridProjection.from_scale(ox, oy, half_w, RATIO * half_w)


def to_fixed_view(projection: GridProjection) -> tuple[float, float, float]:
    n = float(GRID_SIZE)
    corners = [(0.0, 0.0), (n, 0.0), (n, n), (0.0, n)]
    rows, target = [], []
    for u, v in corners:
        x, y = projection.tile_to_pixel(u, v)
        rows += [[1.0, 0.0, u - v], [0.0, 1.0, RATIO * (u + v)]]
        target += [float(x), float(y)]
    ox, oy, a = np.linalg.lstsq(np.array(rows), np.array(target), rcond=None)[0]
    return float(ox), float(oy), float(a)


def _axis() -> np.ndarray:
    return (np.arange(GRID_SIZE * SAMPLES) + 0.5) / SAMPLES


def _rectify(channel: np.ndarray, projection: GridProjection) -> np.ndarray:
    t = _axis()
    v, u = np.meshgrid(t, t, indexing="ij")
    x, y = projection.tile_to_pixel(u, v)
    h, w = channel.shape
    x, y = x - 0.5, y - 0.5
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    fx, fy = np.clip(x - x0, 0, 1), np.clip(y - y0, 0, 1)
    top = channel[y0, x0] * (1 - fx) + channel[y0, x0 + 1] * fx
    bottom = channel[y0 + 1, x0] * (1 - fx) + channel[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def _windows():
    starts = np.arange(0, GRID_SIZE - WINDOW + 1, STEP)
    for a in starts:
        for b in starts:
            yield int(a), int(b)


def _line_phase(light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = []
    for axis in (1, 0):
        side = np.minimum(np.roll(light, 2, axis), np.roll(light, -2, axis))
        dark = np.clip(side - light, 0, 20)
        dark = dark if axis == 1 else dark.T
        wave = np.exp(-2j * np.pi * (np.arange(SAMPLES) + 0.5) / SAMPLES)
        rows = []
        for along, across in _windows():
            block = dark[along * SAMPLES : (along + WINDOW) * SAMPLES, across * SAMPLES : (across + WINDOW) * SAMPLES]
            profile = block.reshape(block.shape[0], WINDOW, SAMPLES).mean((0, 1))
            z = (profile * wave).sum() / max(profile.sum(), 1e-9)
            c, a = across + WINDOW / 2, along + WINDOW / 2
            u, v = (c, a) if axis == 1 else (a, c)
            rows.append((u, v, -np.angle(z) / (2 * np.pi), abs(z)))
        out.append(np.array(rows))
    return out[0], out[1]


def _checker_phase(light: np.ndarray, sat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = _axis()
    v, u = np.meshgrid(t, t, indexing="ij")
    dull = sat < 0.45
    middle = float(np.median(light[dull])) if dull.any() else float(np.median(light))
    ground = (np.abs(light - middle) < 28).astype(float)
    minus, plus = np.exp(-1j * np.pi * (u - v)), np.exp(-1j * np.pi * (u + v))
    where, zm, zp = [], [], []
    for a, b in _windows():
        s = (slice(a * SAMPLES, (a + WINDOW) * SAMPLES), slice(b * SAMPLES, (b + WINDOW) * SAMPLES))
        w = ground[s]
        if w.mean() < 0.25:
            continue
        d = (light[s] - (light[s] * w).sum() / w.sum()) * w
        where.append((b + WINDOW / 2, a + WINDOW / 2))
        zm.append((d * minus[s]).sum() / w.sum())
        zp.append((d * plus[s]).sum() / w.sum())
    where, zm, zp = np.array(where), np.array(zm), np.array(zp)
    best = None
    for sign in (1, -1):
        dm, dp = -np.angle(sign * zm) / np.pi, -np.angle(-sign * zp) / np.pi
        far = np.average(np.abs(dm), weights=np.abs(zm)) + np.average(np.abs(dp), weights=np.abs(zp))
        if best is None or far < best[0]:
            best = (far, dm, dp)
    _, dm, dp = best
    trust = np.minimum(np.abs(zm), np.abs(zp))
    return np.c_[where, (dm + dp) / 2, trust], np.c_[where, (dp - dm) / 2, trust]


def _fit(params, along_u: np.ndarray, along_v: np.ndarray) -> tuple[tuple[float, float, float], float]:
    ox, oy, a = params
    n_u, n_v = len(along_u), len(along_v)
    rows = np.r_[
        np.c_[np.full(n_u, 0.5), np.full(n_u, 0.5), along_u[:, 0]],
        np.c_[np.full(n_v, -0.5), np.full(n_v, 0.5), along_v[:, 1]],
    ]
    target = np.r_[along_u[:, 2], along_v[:, 2]]
    base = np.r_[along_u[:, 3], along_v[:, 3]] ** 2
    weight = base / base.sum()
    for _ in range(20):
        root = np.sqrt(weight)
        solution = np.linalg.lstsq(rows * root[:, None], target * root, rcond=None)[0]
        rest = target - rows @ solution
        scale = 1.4826 * np.median(np.abs(rest)) + 1e-3
        weight = base / base.sum() / (1 + (rest / (2 * scale)) ** 2)
    p, q, s = solution
    return (ox + p * a, oy + q * RATIO * a, a * (1 + s)), float(np.median(np.abs(rest)))


def _lock(light: np.ndarray, sat: np.ndarray, start: tuple[float, float, float], signal: str, rounds: int = 8):
    params, residual = start, float("inf")
    for _ in range(rounds):
        projection = fixed_view(*params)
        rectified = _rectify(light, projection)
        if signal == "line":
            phases = _line_phase(rectified)
        else:
            phases = _checker_phase(rectified, _rectify(sat, projection))
        new, residual = _fit(params, *phases)
        moved = max(abs(new[0] - params[0]), abs(new[1] - params[1]), abs(new[2] - params[2]) * GRID_SIZE)
        params = new
        if moved < 0.05:
            break
    return params, residual


def corner_shift(old: GridProjection, new: GridProjection) -> float:
    n = float(GRID_SIZE)
    worst = 0.0
    for u, v in ((0.0, 0.0), (n, 0.0), (n, n), (0.0, n)):
        nu, nv = new.pixel_to_tile(*old.tile_to_pixel(u, v))
        worst = max(worst, abs(float(nu) - u), abs(float(nv) - v))
    return worst


def lock_to_tiles(image: Image.Image, projection: GridProjection, signal: str | None = None) -> TileLock:
    if signal is not None and signal not in SIGNALS:
        raise ValueError(f"signal 只能是 {SIGNALS}，收到 {signal!r}")
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    light = rgb @ np.array([0.299, 0.587, 0.114])
    high = rgb.max(-1)
    sat = (high - rgb.min(-1)) / np.maximum(high, 1.0)
    start = to_fixed_view(projection)
    best = None
    for name in (signal,) if signal else SIGNALS:
        params, residual = _lock(light, sat, start, name)
        if best is None or residual < best[1]:
            best = (params, residual, name)
    params, residual, name = best
    locked = fixed_view(*params)
    return TileLock(locked, name, residual, corner_shift(projection, locked))
