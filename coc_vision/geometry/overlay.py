from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

Frame = tuple[int, int, int, int]
WHITE, BLACK = 240, 30
LOOK_IN = (0.3, 0.6, 0.7, 0.97)
ROW = (0.022, 0.045)
ABOVE, BESIDE, BELOW = 2.75, 0.15, 0.2


def replay_text(image: Image.Image, frame: Frame | None = None) -> tuple[float, float, float, float] | None:
    left, top, right, bottom = frame or (0, 0, *image.size)
    width, height = right - left, bottom - top
    if min(width, height) < 100:
        return None
    box = tuple(round(o + s * v) for o, s, v in zip((left, top) * 2, (width, height) * 2, LOOK_IN))
    a = np.asarray(image.convert("RGB").crop(box))
    reach = max(3, round(height / 300))
    edge = Image.fromarray(((a.max(2) < BLACK) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * reach + 1))
    text = (a.min(2) > WHITE) & (np.asarray(edge) > 0)
    rows = np.flatnonzero(text.sum(1) >= max(6, 0.008 * height))
    if not len(rows):
        return None
    line = max(np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1), key=lambda r: text[r].sum())
    if not ROW[0] <= len(line) / height <= ROW[1]:
        return None
    columns, h = np.flatnonzero(text[line].any(0)), len(line)
    if not 2.5 * h <= columns[-1] - columns[0] <= 9 * h:
        return None
    return (box[0] + columns[0] - BESIDE * h, box[1] + line[0] - ABOVE * h,
            box[0] + columns[-1] + BESIDE * h, box[1] + line[-1] + BELOW * h)


def share_under(box: tuple[float, float, float, float], cover: tuple[float, float, float, float] | None) -> float:
    if cover is None:
        return 0.0
    x1, y1, x2, y2 = box
    wide, high = min(x2, cover[2]) - max(x1, cover[0]), min(y2, cover[3]) - max(y1, cover[1])
    return max(0.0, wide) * max(0.0, high) / max((x2 - x1) * (y2 - y1), 1e-9)
