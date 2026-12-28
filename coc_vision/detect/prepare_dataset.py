from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "data" / "raw" / "findthisbase"
OUT_DIR = ROOT / "data" / "yolo" / "findthisbase"
CLASS_MAP_FILE = ROOT / "data" / "class_map_findthisbase.json"

SPLITS = {"train": "train", "valid": "val", "test": "test"}


def main() -> None:
    with open(CLASS_MAP_FILE, encoding="utf-8") as f:
        class_map: dict[str, str] = json.load(f)["map"]

    names = sorted(set(class_map.values()))
    index_of = {name: i for i, name in enumerate(names)}

    for raw_split, yolo_split in SPLITS.items():
        src = RAW_DIR / raw_split
        with open(src / "_annotations.coco.json", encoding="utf-8") as f:
            coco = json.load(f)

        category_name = {c["id"]: c["name"] for c in coco["categories"]}
        boxes_of_image: dict[int, list[dict]] = {}
        for ann in coco["annotations"]:
            boxes_of_image.setdefault(ann["image_id"], []).append(ann)

        img_out = OUT_DIR / "images" / yolo_split
        lbl_out = OUT_DIR / "labels" / yolo_split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        counter: Counter[str] = Counter()
        for image in coco["images"]:
            width, height = image["width"], image["height"]
            lines = []
            for ann in boxes_of_image.get(image["id"], []):
                building_id = class_map[category_name[ann["category_id"]]]
                x, y, w, h = ann["bbox"]
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(width), x + w), min(float(height), y + h)
                if x2 <= x1 or y2 <= y1:
                    continue
                cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
                bw, bh = (x2 - x1) / width, (y2 - y1) / height
                lines.append(f"{index_of[building_id]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                counter[building_id] += 1

            shutil.copyfile(src / image["file_name"], img_out / image["file_name"])
            label_name = Path(image["file_name"]).with_suffix(".txt").name
            with open(lbl_out / label_name, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

        print(f"{yolo_split}: {len(coco['images'])} 张图, {sum(counter.values())} 个框")

    yaml_lines = [
        f"path: {OUT_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    yaml_lines += [f"  {i}: {name}" for i, name in enumerate(names)]
    with open(OUT_DIR / "dataset.yaml", "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")
    print("类别:", names)
    print("已写出", OUT_DIR / "dataset.yaml")


if __name__ == "__main__":
    main()
