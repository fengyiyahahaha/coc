from __future__ import annotations

import json
from typing import Mapping, Sequence

import numpy as np
from PIL import Image

from coc_vision.paths import data_dir
from coc_vision.schema import Detection

COLORS_FILE = data_dir() / "building_colors_th19.json"
MIN_BUILDINGS = 20
TOLERANCE = 0.08


def load_colors() -> dict[str, np.ndarray]:
    if not COLORS_FILE.is_file():
        return {}
    rows = json.loads(COLORS_FILE.read_text(encoding="utf-8"))["rgb"]
    return {cls: np.array(rgb, dtype=float) for cls, rgb in rows.items()}


def box_color(pixels: np.ndarray, det: Detection) -> np.ndarray | None:
    w, h = det.x2 - det.x1, det.y2 - det.y1
    x0, x1 = max(0, int(det.x1 + 0.2 * w)), int(det.x2 - 0.2 * w)
    y0, y1 = max(0, int(det.y1 + 0.15 * h)), int(det.y2 - 0.15 * h)
    part = pixels[y0:y1, x0:x1]
    return part.reshape(-1, 3).mean(0) if part.shape[0] > 2 and part.shape[1] > 2 else None


def estimate_gain(image: Image.Image, detections: Sequence[Detection], colors: Mapping[str, np.ndarray]) -> np.ndarray:
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    ratios = []
    for d in detections:
        color = box_color(pixels, d) if d.cls in colors else None
        if color is not None:
            ratios.append(color / np.maximum(colors[d.cls], 1.0))
    if len(ratios) < MIN_BUILDINGS:
        return np.ones(3)
    return np.median(np.array(ratios), axis=0)


def balance(
    image: Image.Image, detections: Sequence[Detection], colors: Mapping[str, np.ndarray] | None = None
) -> tuple[Image.Image, np.ndarray]:
    gain = estimate_gain(image, detections, load_colors() if colors is None else colors)
    if np.abs(gain - 1).max() < TOLERANCE or gain.min() < 0.2:
        return image, gain
    tables = [[min(255, round(v / g)) for v in range(256)] for g in gain]
    return image.convert("RGB").point(tables[0] + tables[1] + tables[2]), gain


def main() -> None:
    from coc_vision.geometry.gridfit import load_anchor_table
    from coc_vision.geometry.layout_truth import ANCHORS_TH19, load_truth, standard_boxes, truth_names, write_if_changed
    from coc_vision.geometry.measure_anchors import shot_path

    table = load_anchor_table(ANCHORS_TH19)
    seen: dict[str, list[np.ndarray]] = {}
    for name in truth_names():
        pixels = np.asarray(Image.open(shot_path(name)).convert("RGB"), dtype=np.float32)
        for d in standard_boxes(load_truth(name), table):
            seen.setdefault(d.cls, []).append(box_color(pixels, d))
    rgb = {cls: [round(float(v), 1) for v in np.median(np.array(rows), axis=0)] for cls, rows in sorted(seen.items())}
    text = json.dumps(
        {"rgb": rgb},
        ensure_ascii=False, indent=1)
    write_if_changed(COLORS_FILE, text + "\n")
    print(f"{len(rgb)} 类，已写出 {COLORS_FILE}")


if __name__ == "__main__":
    main()
