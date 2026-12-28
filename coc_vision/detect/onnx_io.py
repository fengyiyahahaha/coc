from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from coc_vision.schema import Detection

PAD_VALUE = 114
MAX_ASPECT = 16 / 9


@dataclass
class LetterboxInfo:

    scale: float
    pad_x: int
    pad_y: int
    width: int
    height: int
    crop_x: int = 0


def letterbox(
    image: Image.Image, size: int = 1280, max_aspect: float | None = MAX_ASPECT, max_scale: float | None = None
) -> tuple[np.ndarray, LetterboxInfo]:
    image = image.convert("RGB")
    full_width, full_height = image.size
    crop_x = 0
    if max_aspect and full_width / full_height > max_aspect + 1e-6:
        crop_w = round(full_height * max_aspect)
        crop_x = (full_width - crop_w) // 2
        image = image.crop((crop_x, 0, crop_x + crop_w, full_height))
    width, height = image.size
    scale = min(size / width, size / height, max_scale or float("inf"))
    new_w, new_h = round(width * scale), round(height * scale)
    resized = image.resize((new_w, new_h), Image.BILINEAR) if (new_w, new_h) != (width, height) else image
    pad_x = int(round((size - new_w) / 2 - 0.1))
    pad_y = int(round((size - new_h) / 2 - 0.1))
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = np.asarray(resized)
    array = canvas.astype(np.float32) / 255.0
    array = array.transpose(2, 0, 1)[None]
    info = LetterboxInfo(scale, pad_x, pad_y, full_width, full_height, crop_x)
    return np.ascontiguousarray(array), info


def box_iou_one_to_many(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size:
        best = int(order[0])
        keep.append(best)
        if order.size == 1:
            break
        rest = order[1:]
        overlap = box_iou_one_to_many(boxes[best], boxes[rest])
        order = rest[overlap <= iou_threshold]
    return keep


def decode(
    output: np.ndarray,
    info: LetterboxInfo,
    names: list[str],
    conf: float = 0.25,
    iou: float = 0.7,
) -> list[Detection]:
    data = np.asarray(output, dtype=np.float32)
    if data.ndim == 3:
        data = data[0]
    data = data.T
    scores_all = data[:, 4:]
    cls = np.argmax(scores_all, axis=1)
    score = scores_all[np.arange(len(cls)), cls]
    mask = score >= conf
    data, cls, score = data[mask], cls[mask], score[mask]
    if not len(data):
        return []

    cx, cy, w, h = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    keep = nms(boxes, score, iou)

    detections = []
    for i in keep:
        x1 = (boxes[i, 0] - info.pad_x) / info.scale + info.crop_x
        y1 = (boxes[i, 1] - info.pad_y) / info.scale
        x2 = (boxes[i, 2] - info.pad_x) / info.scale + info.crop_x
        y2 = (boxes[i, 3] - info.pad_y) / info.scale
        detections.append(
            Detection(
                cls=names[int(cls[i])],
                x1=float(min(max(x1, 0.0), info.width)),
                y1=float(min(max(y1, 0.0), info.height)),
                x2=float(min(max(x2, 0.0), info.width)),
                y2=float(min(max(y2, 0.0), info.height)),
                conf=float(score[i]),
            )
        )
    return detections


def load_model_meta(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def detect_with_runner(
    image: Image.Image,
    run: Callable[[np.ndarray], np.ndarray],
    names: list[str],
    size: int = 1280,
    conf: float = 0.25,
    iou: float = 0.7,
) -> list[Detection]:
    array, info = letterbox(image, size)
    return decode(run(array), info, names, conf=conf, iou=iou)


def make_onnxruntime_runner(model_path: str | Path) -> Callable[[np.ndarray], np.ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return lambda array: session.run(None, {input_name: array})[0]
