"""Windows 本机选图和离线皮肤复核。只读图片，不接入游戏。"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["COC_VISION_DATA"] = str(ROOT / "data")

from coc_vision import pipeline
from coc_vision.checklist import middle_of, name_of
from coc_vision.detect import onnx_io, zoom
from coc_vision.geometry.boundary import Boundary
from coc_vision.geometry.gridfit import anchor_table_for
from coc_vision.schema import Building
from coc_vision.screenshot import inspect_file


def select_file():
    dialog = """
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    Add-Type -AssemblyName System.Windows.Forms
    $d = New-Object System.Windows.Forms.OpenFileDialog
    $d.Title = '阵眼 · 选择一张完整阵型截图'
    $d.Filter = '游戏截图|*.png;*.jpg;*.jpeg;*.webp;*.bmp'
    if ($d.ShowDialog() -eq 'OK') { [Console]::Write($d.FileName) }
    $d.Dispose()
    """
    exe = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    return subprocess.check_output([str(exe), "-NoProfile", "-STA", "-Command", dialog], encoding="utf-8-sig")


def review(file, output, original=False):
    assets = ROOT / "mobile_assets"
    meta = onnx_io.load_model_meta(assets / "detector.json")
    table = anchor_table_for(meta["names"])
    run = onnx_io.make_onnxruntime_runner(assets / "detector.onnx")
    if original:
        with Image.open(file) as source:
            if source.format not in ("PNG", "JPEG", "WEBP", "BMP") or source.width * source.height > 32000000:
                raise ValueError("请选择不超过 3200 万像素的 PNG、JPG、WEBP 或 BMP 截图。")
            image = ImageOps.exif_transpose(source).convert("RGB")
        looks = zoom.look_closely(image, run, meta["names"], table, meta["size"])
        screen_notes = []
    else:
        image, looks, screen_notes = inspect_file(file, run, meta["names"], table, meta["size"])
    if len(looks.detections) < 3:
        raise ValueError("可见建筑不足，请换一张能看清完整阵型的截图。")
    align = None
    if looks.projection is not None and looks.placements == 1:
        x, y = looks.projection.tile_to_pixel(22, 22)
        if 0 <= x <= image.width and 0 <= y <= image.height:
            align = Boundary(float(x), float(y), 44 * float(looks.projection.matrix[0, 0]), 0)
    rec = pipeline.recognize(image, looks=looks, table=table, boundary=align, use_skins=not original)
    rec.notes[:0] = screen_notes
    folder = output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    temp = folder.with_suffix(".pending")
    temp.mkdir(parents=True)
    image.save(temp / "screen.png")
    pipeline.render_outputs(image, rec, temp)
    layout = rec.layout
    unsure = {(r["tx"], r["ty"]) for r in layout.meta.get("doubtful", [])}
    points = []
    for s in layout.meta.get("skins", []):
        p = Building(s["type"], s["tx"], s["ty"])
        x, y = middle_of(p, rec.projection, table)
        points.append(dict(x=x / image.width, y=y / image.height, grid=f"({p.tx}, {p.ty})",
                           kind=name_of(p.type), skin=s["series"] + " · " + s["name"],
                           rule=s["rule"], prior=name_of(s["previous"]),
                           check=(p.tx, p.ty) in unsure, score=s["similarity"]))
    points.sort(key=lambda p: (p["prior"] == p["kind"], not p["check"], p["skin"], p["y"]))
    matches = len(points)
    tagged = {(s["tx"], s["ty"]) for s in layout.meta.get("skins", [])}
    for b in layout.buildings:
        if (b.tx, b.ty) not in unsure or (b.tx, b.ty) in tagged:
            continue
        x, y = middle_of(b, rec.projection, table)
        points.append(dict(x=x / image.width, y=y / image.height, grid=f"({b.tx}, {b.ty})",
                           kind=name_of(b.type), skin="原图核对 · 系列待定", prior=name_of(b.type),
                           rule="unsure", check=True, score=None))
    for s in layout.meta.get("left_out", []):
        b = Building(s["type"], s["tx"], s["ty"])
        x, y = middle_of(b, rec.projection, table)
        points.append(dict(x=x / image.width, y=y / image.height, grid=f"({b.tx}, {b.ty})",
                           kind=name_of(b.type), skin="候选 · 未加入地图", prior=name_of(b.type),
                           rule="excluded", check=True, score=None))
    report = dict(points=points, matches=matches, count=len(layout.buildings), walls=len(layout.walls),
                  notes=rec.notes[len(screen_notes):], screen=screen_notes, size=image.size,
                  original=original, aligned=align is not None,
                  scale=image.width / max(1, rec.projection.matrix[0, 0] * 9))
    html = Path(__file__).with_name("skin_review.html").read_text("utf-8")
    data = json.dumps(report, allow_nan=False, ensure_ascii=False).replace("<", "\\u003c")
    page = html.replace("/*RESULT*/", data)
    (temp / "复核.html").write_text(page, "utf-8")
    temp.rename(folder)
    return folder / "复核.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?")
    parser.add_argument("--out", type=Path, default=ROOT.parent / "识别结果")
    parser.add_argument("--original", action="store_true", help="使用原版判定规则")
    parser.add_argument("--no-open", action="store_true", help="仅输出结果文件")
    args = parser.parse_args()
    file = args.image or select_file()
    if not file:
        return
    print("正在识别，请稍候…", flush=True)
    page = review(Path(file), args.out.resolve(), args.original)
    print(page)
    if not args.no_open:
        os.startfile(str(page))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, Image.DecompressionBombError, subprocess.SubprocessError) as error:
        print(f"未完成识别。{error}", file=sys.stderr)
        sys.exit(1)
