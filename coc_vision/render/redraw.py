from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from coc_vision.fonts import candidate_font_files
from coc_vision.geometry.projection import GridProjection
from coc_vision.schema import BUILDINGS, GRID_SIZE, Detection, Layout, load_layout

DEFAULT_ASPECT = 0.75

SUPERSAMPLE = 2

DEFAULT_FONT_DIR = Path(r"C:\Windows\Fonts")
FONT_CANDIDATES = ["msyh.ttc", "msyhbd.ttc", "simhei.ttf", "Deng.ttf", "simsun.ttc"]

CATEGORY_COLORS: dict[str, tuple[int, int, int]] = {
    "core": (248, 186, 80),
    "defense": (238, 120, 106),
    "hero": (176, 138, 214),
    "resource": (84, 194, 180),
    "army": (110, 162, 246),
    "other": (176, 176, 176),
}
UNKNOWN_COLOR = (176, 176, 176)
WALL_COLOR = (112, 100, 88)

CATEGORY_NAMES: dict[str, tuple[str, str]] = {
    "core": ("核心", "core"),
    "defense": ("防御", "defense"),
    "hero": ("英雄", "hero"),
    "resource": ("资源", "resource"),
    "army": ("军队", "army"),
    "other": ("其他", "other"),
}
WALL_NAME = ("城墙", "wall")

BACKGROUND_COLOR = (247, 246, 242)
GROUND_COLOR = (231, 238, 221)
GRID_LINE_COLOR = (202, 213, 190)
GRID_BORDER_COLOR = (120, 138, 104)
TEXT_COLOR = (28, 28, 28)
AXIS_COLOR = (110, 110, 110)


def find_chinese_font(font_dir: str | Path | None = DEFAULT_FONT_DIR) -> Path | None:
    if font_dir is None:
        return None
    try:
        folder = Path(font_dir)
        if folder == DEFAULT_FONT_DIR:
            paths = candidate_font_files()
        else:
            paths = [folder / name for name in FONT_CANDIDATES]
        for path in paths:
            if not path.is_file():
                continue
            try:
                ImageFont.truetype(str(path), 12)
            except Exception:
                continue
            return path
    except OSError:
        return None
    return None


class LabelFont:

    def __init__(self, font_dir: str | Path | None = DEFAULT_FONT_DIR) -> None:
        self.path = find_chinese_font(font_dir)
        self.chinese = self.path is not None
        self._cache: dict[int, ImageFont.ImageFont] = {}

    def get(self, size: int):
        size = max(int(size), 1)
        if size not in self._cache:
            self._cache[size] = self._load(size)
        return self._cache[size]

    def _load(self, size: int):
        if self.path is not None:
            try:
                return ImageFont.truetype(str(self.path), size)
            except Exception:
                self.chinese = False
        try:
            return ImageFont.load_default(size)
        except TypeError:
            return ImageFont.load_default()

    def pick(self, zh: str, en: str) -> str:
        return zh if self.chinese else en

    def building_label(self, building_type: str) -> str:
        info = BUILDINGS.get(building_type)
        if info is None:
            return building_type
        return self.pick(str(info.get("name_zh", building_type)), building_type)


def fit_isometric_projection(
    width: int, height: int, aspect: float = DEFAULT_ASPECT, margin: float | None = None
) -> GridProjection:
    if aspect <= 0:
        raise ValueError("aspect 必须是正数")
    if margin is None:
        margin = 0.07 * width
    span = 2 * GRID_SIZE
    half_w = min((width - 2 * margin) / span, (height - 2 * margin) / (span * aspect))
    if half_w <= 0:
        raise ValueError("图片太小，放不下地图")
    half_h = half_w * aspect
    ox = width / 2
    oy = (height - span * half_h) / 2
    return GridProjection.from_scale(ox, oy, half_w, half_h)


def topdown_projection(cell: float, margin: float) -> GridProjection:
    return GridProjection([[cell, 0.0, margin], [0.0, cell, margin]])


def draw_isometric(
    layout: Layout,
    width: int = 1400,
    height: int | None = None,
    aspect: float = DEFAULT_ASPECT,
    projection: GridProjection | None = None,
    font_dir: str | Path | None = DEFAULT_FONT_DIR,
    show_labels: bool = True,
    show_legend: bool = True,
) -> Image.Image:
    if height is None:
        margin = 0.07 * width
        height = int(round((width - 2 * margin) * aspect + 2 * margin))
    if projection is None:
        projection = fit_isometric_projection(width, height, aspect)

    fonts = LabelFont(font_dir)
    big = Image.new("RGB", (width * SUPERSAMPLE, height * SUPERSAMPLE), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(big)
    big_projection = projection.scaled_about(SUPERSAMPLE, 0.0, 0.0)

    _paint_ground_and_grid(draw, big_projection, fonts)
    _paint_layout(draw, layout, big_projection, fonts, show_labels=show_labels)
    if show_legend:
        pad = 12 * SUPERSAMPLE
        _paint_legend(draw, pad, pad, fonts, horizontal=False)

    return big.resize((width, height), Image.LANCZOS)


def draw_topdown(
    layout: Layout,
    cell: int = 18,
    font_dir: str | Path | None = DEFAULT_FONT_DIR,
    show_labels: bool = True,
    show_legend: bool = True,
) -> Image.Image:
    width, height = topdown_size(cell, show_legend)
    margin = _topdown_margin(cell)
    projection = topdown_projection(cell, margin)

    fonts = LabelFont(font_dir)
    big = Image.new("RGB", (width * SUPERSAMPLE, height * SUPERSAMPLE), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(big)
    big_projection = projection.scaled_about(SUPERSAMPLE, 0.0, 0.0)

    _paint_ground_and_grid(draw, big_projection, fonts)
    _paint_layout(draw, layout, big_projection, fonts, show_labels=show_labels)
    if show_legend:
        legend_y = (margin + GRID_SIZE * cell + 10) * SUPERSAMPLE
        _paint_legend(draw, margin * SUPERSAMPLE, legend_y, fonts, horizontal=True)

    return big.resize((width, height), Image.LANCZOS)


def _topdown_margin(cell: int) -> int:
    return max(int(round(3.5 * cell)), 40)


def topdown_size(cell: int = 18, show_legend: bool = True) -> tuple[int, int]:
    if cell < 2:
        raise ValueError("cell 至少是 2 像素")
    margin = _topdown_margin(cell)
    side = GRID_SIZE * cell + 2 * margin
    return (side, side + (30 if show_legend else 0))


READABLE_HALF_W = 20


def draw_overlay(
    image: Image.Image,
    layout: Layout,
    projection: GridProjection,
    font_dir: str | Path | None = DEFAULT_FONT_DIR,
    fill_alpha: int = 70,
    show_labels: bool = True,
    show_map_border: bool = True,
) -> Image.Image:
    fill_alpha = max(0, min(255, int(fill_alpha)))
    fonts = LabelFont(font_dir)
    width, height = image.size

    layer = Image.new("RGBA", (width * SUPERSAMPLE, height * SUPERSAMPLE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    big_projection = projection.scaled_about(SUPERSAMPLE, 0.0, 0.0)

    if show_map_border:
        border = [_xy(p) for p in big_projection.map_corners()]
        draw.line(border + [border[0]], fill=(255, 255, 255, 220), width=2 * SUPERSAMPLE)
    _paint_layout(
        draw, layout, big_projection, fonts, show_labels=show_labels, fill_alpha=fill_alpha
    )

    layer = layer.resize((width, height), Image.LANCZOS)
    base = image.convert("RGBA")
    return Image.alpha_composite(base, layer).convert("RGB")


def close_up(image: Image.Image, projection: GridProjection) -> tuple[Image.Image, GridProjection]:
    half_w, half_h = float(projection.matrix[0, 0]), float(projection.matrix[1, 0])
    xs, ys = zip(*projection.map_corners())
    box = (
        max(0, int(min(xs) - 3 * half_w)), max(0, int(min(ys) - 8 * half_h)),
        min(image.width, int(max(xs) + 3 * half_w)), min(image.height, int(max(ys) + 3 * half_h)),
    )
    if box[2] - box[0] < 100 or box[3] - box[1] < 100:
        return image, projection
    scale = min(max(1.0, READABLE_HALF_W / half_w), 4.0)
    m = projection.matrix.copy()
    m[0, 2] -= box[0]
    m[1, 2] -= box[1]
    picture = image.convert("RGB").crop(box)
    if scale > 1:
        picture = picture.resize((round(picture.width * scale), round(picture.height * scale)), Image.LANCZOS)
    return picture, GridProjection(m).scaled_about(scale, 0.0, 0.0)


def mark_spots(
    image: Image.Image, projection: GridProjection, spots: Sequence[tuple[int, int, int]],
    color: tuple[int, int, int] = (255, 140, 0),
) -> Image.Image:
    result = image.convert("RGB")
    draw = ImageDraw.Draw(result)
    width = max(3, round(float(projection.matrix[0, 0]) / 5))
    for tx, ty, n in spots:
        corners = [_xy(p) for p in projection.footprint_polygon(tx, ty, n)]
        draw.line([*corners, corners[0], corners[1]], fill=color, width=width, joint="curve")
    return result


GOLD, BRIGHT_GOLD, DARK_GOLD = (255, 184, 20), (255, 240, 150), (176, 104, 0)


def glow_spots(
    image: Image.Image, projection: GridProjection, spots: Sequence[tuple[int, int, int, str]],
    font_dir: str | Path | None = DEFAULT_FONT_DIR,
) -> Image.Image:
    result = image.convert("RGB")
    fonts = LabelFont(font_dir)
    half_w, half_h = float(projection.matrix[0, 0]), float(projection.matrix[1, 0])
    line = max(2, round(half_w / 8))
    names = []
    for tx, ty, n, name in sorted(spots, key=lambda s: s[0] + s[1]):
        corners = [_xy(p) for p in projection.footprint_polygon(tx, ty, n)]
        xs, ys = zip(*corners)
        pad, beam = 2.4 * half_w, 1.8 * n * half_h
        left, top = math.floor(min(xs) - pad), math.floor(min(ys) - beam)
        size = math.ceil(max(xs) + pad) - left, math.ceil(max(ys) + pad) - top
        shape = [(x - left, y - top) for x, y in corners]
        ground = Image.new("L", size, 0)
        ImageDraw.Draw(ground).polygon(shape, fill=255)
        inside = ground.filter(ImageFilter.GaussianBlur(0.35 * half_w)).point(lambda v: 255 - int(v * 0.75))
        halo = ImageChops.multiply(ground.filter(ImageFilter.GaussianBlur(0.9 * half_w)).point(lambda v: min(255, v * 2)), inside)
        x1, x2, bottom, middle = min(xs) - left, max(xs) - left, max(ys) - top, (min(ys) + max(ys)) / 2 - top
        column = Image.new("L", size, 0)
        ImageDraw.Draw(column).polygon([(x1, 0), (x1, middle), ((x1 + x2) / 2, bottom), (x2, middle), (x2, 0)], fill=120)
        fade = Image.new("L", size, 255)
        fade.paste(Image.linear_gradient("L").resize((size[0], max(1, round(middle)))), (0, 0))
        column = ImageChops.multiply(column.filter(ImageFilter.GaussianBlur(0.3 * half_w)), fade)
        alpha = ImageChops.lighter(halo.point(lambda v: int(v * 0.85)), column)
        result.paste(GOLD, (left, top), alpha)
        draw = ImageDraw.Draw(result)
        for color, width in ((DARK_GOLD, 2 * line + 1), (BRIGHT_GOLD, line)):
            draw.line([*corners, corners[0], corners[1]], fill=color, width=width, joint="curve")
        names.append(((min(xs) + max(xs)) / 2, max(ys) + 2 * line, min(ys) - 2 * line, f"{name}？"))
    if fonts.chinese:
        text_size = round(min(max(half_w * 0.85, 13), 26))
        font = fonts.get(text_size)
        draw = ImageDraw.Draw(result)
        for x, below, above, text in names:
            y, anchor = (below, "mt") if below + 1.4 * text_size <= image.height else (above, "mb")
            draw.text((x, y), text, font=font, fill=BRIGHT_GOLD, anchor=anchor, stroke_width=max(2, line), stroke_fill=(70, 40, 0))
    return result


def draw_detections(
    image: Image.Image,
    detections: Sequence[Detection],
    color: tuple[int, int, int] = (255, 235, 59),
    line_width: int = 2,
) -> Image.Image:
    result = image.convert("RGB")
    draw = ImageDraw.Draw(result)
    for det in detections:
        box = [min(det.x1, det.x2), min(det.y1, det.y2), max(det.x1, det.x2), max(det.y1, det.y2)]
        draw.rectangle(box, outline=color, width=line_width)
    return result


def side_by_side(
    left: Image.Image,
    right: Image.Image,
    gap: int = 16,
    background: tuple[int, int, int] = (255, 255, 255),
    titles: tuple[str, str] | None = None,
    font_dir: str | Path | None = DEFAULT_FONT_DIR,
) -> Image.Image:
    target_height = max(left.height, right.height)
    left = _resize_to_height(left.convert("RGB"), target_height)
    right = _resize_to_height(right.convert("RGB"), target_height)

    title_bar = 36 if titles else 0
    canvas = Image.new(
        "RGB", (left.width + gap + right.width, target_height + title_bar), background
    )
    canvas.paste(left, (0, title_bar))
    canvas.paste(right, (left.width + gap, title_bar))

    if titles:
        fonts = LabelFont(font_dir)
        font = fonts.get(20)
        draw = ImageDraw.Draw(canvas)
        centers = [left.width / 2, left.width + gap + right.width / 2]
        for text, center_x in zip(titles, centers):
            if not fonts.chinese and not text.isascii():
                continue
            draw.text((center_x, title_bar / 2), text, font=font, fill=TEXT_COLOR, anchor="mm")
    return canvas


def _resize_to_height(image: Image.Image, height: int) -> Image.Image:
    if image.height == height:
        return image
    width = max(int(round(image.width * height / image.height)), 1)
    return image.resize((width, height), Image.LANCZOS)


def _xy(point: Sequence[float]) -> tuple[float, float]:
    return (float(point[0]), float(point[1]))


def _paint_ground_and_grid(draw: ImageDraw.ImageDraw, projection: GridProjection, fonts: LabelFont) -> None:
    corners = [_xy(p) for p in projection.map_corners()]
    draw.polygon(corners, fill=GROUND_COLOR)

    for i in range(GRID_SIZE + 1):
        draw.line(
            [_xy(projection.tile_to_pixel(i, 0)), _xy(projection.tile_to_pixel(i, GRID_SIZE))],
            fill=GRID_LINE_COLOR,
            width=1 * SUPERSAMPLE,
        )
        draw.line(
            [_xy(projection.tile_to_pixel(0, i)), _xy(projection.tile_to_pixel(GRID_SIZE, i))],
            fill=GRID_LINE_COLOR,
            width=1 * SUPERSAMPLE,
        )
    draw.line(corners + [corners[0]], fill=GRID_BORDER_COLOR, width=2 * SUPERSAMPLE)

    cell_pixels = _cell_pixels(projection)
    tick_font = fonts.get(int(round(min(max(cell_pixels * 0.7, 9 * SUPERSAMPLE), 14 * SUPERSAMPLE))))
    for i in range(0, GRID_SIZE + 1, 4):
        draw.text(_xy(projection.tile_to_pixel(i, -1.3)), str(i), font=tick_font, fill=AXIS_COLOR, anchor="mm")
        draw.text(_xy(projection.tile_to_pixel(-1.3, i)), str(i), font=tick_font, fill=AXIS_COLOR, anchor="mm")
    draw.text(_xy(projection.tile_to_pixel(22, -2.6)), "tx", font=tick_font, fill=AXIS_COLOR, anchor="mm")
    draw.text(_xy(projection.tile_to_pixel(-2.6, 22)), "ty", font=tick_font, fill=AXIS_COLOR, anchor="mm")


def _cell_pixels(projection: GridProjection) -> float:
    m = projection.matrix
    area = abs(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
    return math.sqrt(area)


def _paint_layout(
    draw: ImageDraw.ImageDraw,
    layout: Layout,
    projection: GridProjection,
    fonts: LabelFont,
    show_labels: bool = True,
    fill_alpha: int | None = None,
) -> None:

    def fill_of(color: tuple[int, int, int]):
        return color if fill_alpha is None else (color[0], color[1], color[2], fill_alpha)

    def solid(color: tuple[int, int, int]):
        return color if fill_alpha is None else (color[0], color[1], color[2], 255)

    outline_width = max(int(round(1.5 * SUPERSAMPLE)), 1)

    wall_outline = _darker(WALL_COLOR)
    for wx, wy in layout.walls:
        polygon = [_xy(p) for p in projection.footprint_polygon(wx + 0.12, wy + 0.12, 0.76)]
        draw.polygon(polygon, fill=fill_of(WALL_COLOR))
        draw.line(polygon + [polygon[0]], fill=solid(wall_outline), width=1 * SUPERSAMPLE)

    inset = 0.06
    for building in layout.buildings:
        info = BUILDINGS.get(building.type)
        if info is None:
            continue
        n = int(info["size"])
        color = CATEGORY_COLORS.get(str(info.get("category")), UNKNOWN_COLOR)
        polygon = [
            _xy(p)
            for p in projection.footprint_polygon(building.tx + inset, building.ty + inset, n - 2 * inset)
        ]
        draw.polygon(polygon, fill=fill_of(color))
        draw.line(polygon + [polygon[0]], fill=solid(_darker(color)), width=outline_width)

    if show_labels:
        for building in layout.buildings:
            info = BUILDINGS.get(building.type)
            if info is None:
                continue
            _paint_label(
                draw,
                projection,
                fonts,
                fonts.building_label(building.type),
                building.tx,
                building.ty,
                int(info["size"]),
                outlined=fill_alpha is not None,
            )


def _darker(color: tuple[int, int, int], factor: float = 0.62) -> tuple[int, int, int]:
    return (int(color[0] * factor), int(color[1] * factor), int(color[2] * factor))


def _split_label(text: str) -> str | None:
    if "_" in text:
        middle = len(text) / 2
        positions = [i for i, ch in enumerate(text) if ch == "_"]
        cut = min(positions, key=lambda i: abs(i - middle))
        return text[:cut] + "\n" + text[cut + 1 :]
    if len(text) < 4:
        return None
    cut = (len(text) + 1) // 2
    return text[:cut] + "\n" + text[cut:]


def _paint_label(
    draw: ImageDraw.ImageDraw,
    projection: GridProjection,
    fonts: LabelFont,
    text: str,
    tx: int,
    ty: int,
    n: int,
    outlined: bool = False,
) -> None:
    center = projection.tile_to_pixel(tx + n / 2, ty + n / 2)
    cell_pixels = _cell_pixels(projection)
    min_size = 9 * SUPERSAMPLE
    max_size = int(max(min(cell_pixels * 1.0, 22 * SUPERSAMPLE), min_size))
    spacing = 1 * SUPERSAMPLE

    options = [text]
    split = _split_label(text)
    if split is not None:
        options.append(split)

    best_text, best_size = text, 0
    for option in options:
        for size in range(max_size, min_size - 1, -1):
            box = draw.multiline_textbbox((0, 0), option, font=fonts.get(size), spacing=spacing)
            if _label_fits(projection, center, box[2] - box[0], box[3] - box[1], tx, ty, n):
                if size > best_size:
                    best_text, best_size = option, size
                break
    if best_size == 0:
        best_text, best_size = options[-1], min_size

    stroke = 0
    if outlined:
        stroke = SUPERSAMPLE if best_size >= 12 * SUPERSAMPLE else max(SUPERSAMPLE // 2, 1)

    draw.multiline_text(
        _xy(center),
        best_text,
        font=fonts.get(best_size),
        fill=TEXT_COLOR,
        anchor="mm",
        align="center",
        spacing=spacing,
        stroke_width=stroke,
        stroke_fill=(255, 255, 255),
    )


def _label_fits(
    projection: GridProjection,
    center: tuple[float, float],
    text_width: float,
    text_height: float,
    tx: int,
    ty: int,
    n: int,
) -> bool:
    pad = 0.05
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            u, v = projection.pixel_to_tile(center[0] + sx * text_width, center[1] + sy * text_height)
            if not (tx + pad <= u <= tx + n - pad and ty + pad <= v <= ty + n - pad):
                return False
    return True


def _paint_legend(draw: ImageDraw.ImageDraw, x: float, y: float, fonts: LabelFont, horizontal: bool) -> None:
    items = [(CATEGORY_COLORS[key], fonts.pick(*CATEGORY_NAMES[key])) for key in CATEGORY_COLORS]
    items.append((WALL_COLOR, fonts.pick(*WALL_NAME)))

    box = 14 * SUPERSAMPLE
    gap = 6 * SUPERSAMPLE
    font = fonts.get(13 * SUPERSAMPLE)
    for color, name in items:
        draw.rectangle([x, y, x + box, y + box], fill=color, outline=_darker(color))
        draw.text((x + box + gap, y + box / 2), name, font=font, fill=TEXT_COLOR, anchor="lm")
        if horizontal:
            x += box + gap + draw.textlength(name, font=font) + 3 * gap
        else:
            y += box + gap


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m coc_vision.render.redraw",
        description="把阵型 JSON 画成图片。",
    )
    parser.add_argument("layout", help="阵型 JSON 文件，例如 data/examples/layout_example.json")
    parser.add_argument("output", help="输出图片路径，例如 outputs/geometry/redraw_example.png")
    parser.add_argument(
        "--view",
        choices=["iso", "top", "both"],
        default="iso",
        help="iso：等距视角图（默认）；top：俯视方格图；both：两张左右并排",
    )
    parser.add_argument("--width", type=int, default=1400, help="等距图的宽度（像素），默认 1400")
    parser.add_argument(
        "--aspect",
        type=float,
        default=DEFAULT_ASPECT,
        help="等距图里格子的宽高比（半高/半宽），默认 %s，仅用于画图" % DEFAULT_ASPECT,
    )
    parser.add_argument("--cell", type=int, default=18, help="俯视图每格的边长（像素），默认 18")
    parser.add_argument("--no-labels", action="store_true", help="不写建筑名")
    args = parser.parse_args(argv)

    layout = load_layout(args.layout)
    problems = layout.validate()
    if problems:
        print("注意：阵型有 %d 个问题，例如：%s" % (len(problems), problems[0]))

    labels = not args.no_labels
    if args.view == "iso":
        image = draw_isometric(layout, width=args.width, aspect=args.aspect, show_labels=labels)
    elif args.view == "top":
        image = draw_topdown(layout, cell=args.cell, show_labels=labels)
    else:
        image = side_by_side(
            draw_isometric(layout, width=args.width, aspect=args.aspect, show_labels=labels),
            draw_topdown(layout, cell=args.cell, show_labels=labels),
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    print("已保存 %s（%d x %d 像素）" % (output, image.width, image.height))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
