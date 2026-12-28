from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

R = 0.753
N = 44


@dataclass
class Lattice:

    period: float
    u0: float
    v0: float


@dataclass
class Boundary:
    cx: float
    cy: float
    hw: float
    score: float
    lattice: Lattice | None = None

    def corners(self) -> dict[str, tuple[float, float]]:
        hh = R * self.hw
        return {
            "top": (self.cx, self.cy - hh),
            "right": (self.cx + self.hw, self.cy),
            "bottom": (self.cx, self.cy + hh),
            "left": (self.cx - self.hw, self.cy),
        }

    def projection(self):
        from coc_vision.geometry.calibrate import from_corners

        return from_corners(self.corners())

    def to_dict(self) -> dict:
        return {"cx": self.cx, "cy": self.cy, "hw": self.hw, "ratio": R, "grid": N, "score": self.score,
                "corners": {k: list(v) for k, v in self.corners().items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "Boundary":
        return cls(cx=float(d["cx"]), cy=float(d["cy"]), hw=float(d["hw"]), score=float(d.get("score", 0.0)))


def draw_boundary(image: Image.Image, boundary: Boundary, every: int = 4, dim: float = 0.45) -> Image.Image:
    from PIL import ImageDraw

    base = image.convert("RGB")
    corners = boundary.corners()
    poly = [corners[k] for k in ("top", "right", "bottom", "left")]
    mask = Image.new("L", base.size, 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    dark = Image.eval(base, lambda p: int(p * dim))
    out = Image.composite(base, dark, mask)

    draw = ImageDraw.Draw(out)
    proj = boundary.projection()
    width = max(1, round(base.width / 1000))
    for k in range(every, N, every):
        for a, b in (((k, 0), (k, N)), ((0, k), (N, k))):
            p, q = proj.tile_to_pixel(*a), proj.tile_to_pixel(*b)
            draw.line([(float(p[0]), float(p[1])), (float(q[0]), float(q[1]))], fill=(255, 255, 255), width=width)
    draw.line(poly + [poly[0]], fill=(255, 220, 0), width=3 * width)
    return out


def _edge_maps(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(g)
    d1 = np.array([1.0, R]) / np.hypot(1.0, R)
    d2 = np.array([1.0, -R]) / np.hypot(1.0, R)
    n1 = np.array([-d1[1], d1[0]])
    n2 = np.array([-d2[1], d2[0]])
    s1 = np.clip(np.abs(gx * n1[0] + gy * n1[1]) - 1.5 * np.abs(gx * d1[0] + gy * d1[1]), 0, None)
    s2 = np.clip(np.abs(gx * n2[0] + gy * n2[1]) - 1.5 * np.abs(gx * d2[0] + gy * d2[1]), 0, None)
    return s1, s2


def _profile(coord: np.ndarray, weight: np.ndarray) -> tuple[float, np.ndarray]:
    lo = float(coord.min())
    idx = np.round(coord - lo).astype(int).ravel()
    return lo, np.bincount(idx, weight.ravel()).astype(float)


def _dft(P: np.ndarray, periods: np.ndarray) -> np.ndarray:
    x = np.arange(len(P))
    Pc = (P - np.convolve(P, np.ones(61) / 61, "same")) * np.hanning(len(P))
    return Pc @ np.exp(-2j * np.pi * x[:, None] / periods[None, :])


def _line_energy(P: np.ndarray, lo: float, origin: float, per: float):
    kmin = int(np.ceil((lo - origin) / per))
    kmax = int(np.floor((lo + len(P) - 1 - origin) / per))
    ks = np.arange(kmin, kmax + 1)
    E = np.array([P[max(int(round(origin + k * per - lo)) - 2, 0): int(round(origin + k * per - lo)) + 3].sum() for k in ks])
    return ks, E


def _best_start(E: np.ndarray) -> tuple[float, int | None]:
    best: tuple[float, int | None] = (-1e18, None)
    med = float(np.median(E)) + 1e-9
    for s in range(3, len(E) - N - 3):
        sc = (E[s:s + 3].mean() - E[s - 3:s].mean() + E[s + N - 2:s + N + 1].mean() - E[s + N + 1:s + N + 4].mean()) / med
        if sc > best[0]:
            best = (sc, s)
    return best


def find_boundary(image: Image.Image, work_width: int = 1000) -> Boundary:
    im = image.convert("L")
    W0, H0 = im.size
    k = work_width / W0
    g = np.asarray(im.resize((work_width, round(H0 * k)), Image.BILINEAR), float)
    H, W = g.shape
    s1, s2 = _edge_maps(g)
    ys, xs = np.mgrid[0:H, 0:W]
    lou, Pu = _profile(xs - ys / R, s1)
    lov, Pv = _profile(xs + ys / R, s2)

    periods = np.linspace(0.012 * W, 0.024 * W, 1201)
    A = np.abs(_dft(Pu, periods))
    B = np.abs(_dft(Pv, periods))
    per = float(periods[np.argmax(A / A.max() + B / B.max())])

    phu = np.angle(_dft(Pu, np.array([per]))[0])
    phv = np.angle(_dft(Pv, np.array([per]))[0])
    u0 = lou - phu / (2 * np.pi) * per
    v0 = lov - phv / (2 * np.pi) * per
    ku, Eu = _line_energy(Pu, lou, u0, per)
    kv, Ev = _line_energy(Pv, lov, v0, per)
    su, iu = _best_start(Eu)
    sv, iv = _best_start(Ev)
    if iu is None or iv is None:
        raise ValueError("格线太少，找不到边界：截图是不是没缩到最小？")

    umin = u0 + ku[iu] * per
    vmin = v0 + kv[iv] * per
    um = umin + N * per / 2
    vm = vmin + N * per / 2
    return Boundary(
        cx=(um + vm) / 2 / k,
        cy=R * (vm - um) / 2 / k,
        hw=N * per / 2 / k,
        score=su + sv,
        lattice=Lattice(period=per / k, u0=u0 / k, v0=v0 / k),
    )
