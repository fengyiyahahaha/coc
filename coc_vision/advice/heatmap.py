from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from coc_vision.schema import BUILDINGS, EMPTY, GRID_SIZE, Layout

ZERO_COLOR = (228, 234, 240)

GRADIENT_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (0.00, (255, 247, 188)),
    (0.35, (254, 196, 79)),
    (0.65, (236, 112, 20)),
    (0.85, (204, 40, 30)),
    (1.00, (103, 0, 31)),
]

BACKGROUND = (255, 255, 255)
TEXT_COLOR = (30, 30, 30)
GRID_LINE_COLOR = (255, 255, 255)
WALL_COLOR = (70, 70, 80)
DEFENSE_OUTLINE = (20, 60, 170)
OTHER_OUTLINE = (40, 40, 40)
NOTE_COLOR = (190, 0, 0)

MARGIN_LEFT = 76
MARGIN_TOP = 112
MARGIN_RIGHT = 200
MARGIN_BOTTOM = 84

FONT_CANDIDATES = ["msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc", "Deng.ttf"]


def values_to_colors(values: np.ndarray, vmax: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if vmax <= 0:
        vmax = 1.0
    t = np.clip(values / vmax, 0.0, 1.0)

    positions = [pos for pos, _ in GRADIENT_STOPS]
    channels = []
    for c in range(3):
        channel_stops = [color[c] for _, color in GRADIENT_STOPS]
        channels.append(np.interp(t, positions, channel_stops))
    rgb = np.stack(channels, axis=-1)

    rgb[values <= 0] = ZERO_COLOR
    return np.round(rgb).astype(np.uint8)


def load_font(size: int, font_paths: list[str | Path] | None = None):
    if font_paths is None:
        from coc_vision.fonts import candidate_font_files

        font_paths = candidate_font_files()
    for path in font_paths:
        try:
            return ImageFont.truetype(str(path), size), True
        except OSError:
            continue
    try:
        return ImageFont.load_default(size), False
    except TypeError:
        return ImageFont.load_default(), False


def image_size(cell: int = 20) -> tuple[int, int]:
    map_px = GRID_SIZE * cell
    return MARGIN_LEFT + map_px + MARGIN_RIGHT, MARGIN_TOP + map_px + MARGIN_BOTTOM


def cell_box(tx: int, ty: int, cell: int = 20) -> tuple[int, int, int, int]:
    left = MARGIN_LEFT + tx * cell
    top = MARGIN_TOP + ty * cell
    return left, top, left + cell, top + cell


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    return draw.textlength(text, font=font)


def _draw_text(draw, xy, text, font, fill, anchor="la", outline=None) -> None:
    if outline is not None:
        try:
            draw.text(xy, text, font=font, fill=fill, anchor=anchor,
                      stroke_width=2, stroke_fill=outline)
            return
        except (TypeError, ValueError, OSError):
            pass
    try:
        draw.text(xy, text, font=font, fill=fill, anchor=anchor)
    except (TypeError, ValueError):
        draw.text(xy, text, font=font, fill=fill)


def _draw_rotated_text(image: Image.Image, center: tuple[int, int], text: str, font, fill) -> None:
    probe = ImageDraw.Draw(image)
    width = int(_text_width(probe, text, font)) + 8
    height = int(getattr(font, "size", 12) * 1.6) + 8
    small = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _draw_text(ImageDraw.Draw(small), (width // 2, height // 2), text, font, fill, anchor="mm")
    rotated = small.rotate(90, expand=True)
    position = (center[0] - rotated.width // 2, center[1] - rotated.height // 2)
    image.paste(rotated, position, rotated)


def _wrap_label(draw, text: str, font, max_width: int, max_lines: int, by_word: bool) -> list[str]:
    if by_word:
        return [word for word in text.split("_") if word][:max_lines]

    lines: list[str] = []
    current = ""
    for ch in text:
        if current and _text_width(draw, current + ch, font) > max_width:
            lines.append(current)
            current = ch
        else:
            current += ch
    if current:
        lines.append(current)
    return lines[:max_lines]


def render_heatmap(
    cover: np.ndarray,
    layout: Layout,
    title: str,
    title_en: str | None = None,
    cell: int = 20,
    vmax: float | None = None,
    note: str | None = None,
    note_en: str | None = None,
    defense_types: set[str] | None = None,
    show_numbers: bool = True,
    font_paths: list[str | Path] | None = None,
) -> Image.Image:
    cover = np.asarray(cover)
    if cover.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError(f"覆盖图的形状应该是 ({GRID_SIZE}, {GRID_SIZE})，实际是 {cover.shape}")

    data_max = float(cover.max()) if cover.size else 0.0
    if vmax is None:
        vmax = data_max
    vmax = max(float(vmax), 1.0)

    if defense_types is None:
        defense_types = {
            building_id for building_id, row in BUILDINGS.items()
            if row.get("category") == "defense"
        }

    font_title, has_cjk = load_font(24, font_paths)
    font_normal, _ = load_font(14, font_paths)
    font_small, _ = load_font(max(9, int(cell * 0.55)), font_paths)
    font_number, _ = load_font(max(8, int(cell * 0.5)), font_paths)

    def tr(zh: str, en: str) -> str:
        return zh if has_cjk else en

    map_px = GRID_SIZE * cell
    width, height = image_size(cell)
    x0, y0 = MARGIN_LEFT, MARGIN_TOP

    image = Image.new("RGB", (width, height), BACKGROUND)

    colors = values_to_colors(cover, vmax)
    big = np.repeat(np.repeat(colors, cell, axis=0), cell, axis=1)
    image.paste(Image.fromarray(big, mode="RGB"), (x0, y0))

    draw = ImageDraw.Draw(image)

    for i in range(GRID_SIZE + 1):
        p = i * cell
        draw.line([(x0 + p, y0), (x0 + p, y0 + map_px)], fill=GRID_LINE_COLOR, width=1)
        draw.line([(x0, y0 + p), (x0 + map_px, y0 + p)], fill=GRID_LINE_COLOR, width=1)
    draw.rectangle([x0, y0, x0 + map_px, y0 + map_px], outline=TEXT_COLOR, width=2)

    occupancy = layout.occupancy()
    if show_numbers and np.issubdtype(cover.dtype, np.integer):
        for ty in range(GRID_SIZE):
            for tx in range(GRID_SIZE):
                value = int(cover[ty, tx])
                if value <= 0 or occupancy[ty, tx] != EMPTY:
                    continue
                left, top, right, bottom = cell_box(tx, ty, cell)
                fill = (255, 255, 255) if value / vmax > 0.6 else (90, 80, 60)
                _draw_text(draw, ((left + right) // 2, (top + bottom) // 2),
                           str(value), font_number, fill, anchor="mm")

    inset = max(2, cell // 6)
    for wall_tx, wall_ty in layout.walls:
        if 0 <= wall_tx < GRID_SIZE and 0 <= wall_ty < GRID_SIZE:
            left, top, right, bottom = cell_box(wall_tx, wall_ty, cell)
            draw.rectangle([left + inset, top + inset, right - inset, bottom - inset],
                           fill=WALL_COLOR)

    for building in layout.buildings:
        if building.type not in BUILDINGS:
            continue
        n = building.size
        left, top, _, _ = cell_box(building.tx, building.ty, cell)
        right, bottom = left + n * cell, top + n * cell
        is_defense = building.type in defense_types
        draw.rectangle(
            [left + 1, top + 1, right - 1, bottom - 1],
            outline=DEFENSE_OUTLINE if is_defense else OTHER_OUTLINE,
            width=3 if is_defense else 2,
        )
        if has_cjk:
            label = str(BUILDINGS[building.type].get("name_zh", building.type))
        else:
            label = building.type
        line_height = int(getattr(font_small, "size", 10)) + 2
        lines = _wrap_label(
            draw, label, font_small,
            max_width=n * cell - 4,
            max_lines=max(1, (n * cell - 4) // line_height),
            by_word=not has_cjk,
        )
        text_top = (top + bottom) // 2 - (len(lines) * line_height) // 2
        for k, line in enumerate(lines):
            _draw_text(
                draw, ((left + right) // 2, text_top + k * line_height + line_height // 2),
                line, font_small,
                fill=DEFENSE_OUTLINE if is_defense else OTHER_OUTLINE,
                anchor="mm", outline=(255, 255, 255),
            )

    _draw_text(draw, (16, 12), title if has_cjk else (title_en or "Coverage heatmap"),
               font_title, TEXT_COLOR)
    _draw_text(
        draw, (16, 46),
        tr("俯视图：格子里的数字和颜色 = 能打到这一格中心的防御建筑数量。顺时针转 45 度就是游戏里的菱形。",
           "Top-down view: number/colour = defenses that can hit the tile centre. Rotate 45 deg clockwise for the in-game diamond."),
        font_normal, TEXT_COLOR,
    )

    for i in range(0, GRID_SIZE, 5):
        p = i * cell + cell // 2
        _draw_text(draw, (x0 + p, y0 - 5), str(i), font_normal, TEXT_COLOR, anchor="mb")
        _draw_text(draw, (x0 - 6, y0 + p), str(i), font_normal, TEXT_COLOR, anchor="rm")
    _draw_text(draw, (x0 - 8, y0 - 5), "ty \\ tx", font_normal, TEXT_COLOR, anchor="rb")

    center_x = x0 + map_px // 2
    center_y = y0 + map_px // 2
    _draw_text(draw, (center_x, y0 - 26),
               tr("↑ ty 最小的边 = 屏幕右上", "ty min edge = screen upper-right"),
               font_normal, TEXT_COLOR, anchor="mb")
    _draw_text(draw, (center_x, y0 + map_px + 8),
               tr("↓ ty 最大的边 = 屏幕左下", "ty max edge = screen lower-left"),
               font_normal, TEXT_COLOR, anchor="mt")
    _draw_rotated_text(image, (x0 - 52, center_y),
                       tr("tx 最小的边 = 屏幕左上", "tx min edge = screen upper-left"),
                       font_normal, TEXT_COLOR)
    _draw_rotated_text(image, (x0 + map_px + 18, center_y),
                       tr("tx 最大的边 = 屏幕右下", "tx max edge = screen lower-right"),
                       font_normal, TEXT_COLOR)
    draw = ImageDraw.Draw(image)

    legend_x = x0 + map_px + 50
    legend_y = y0
    _draw_text(draw, (legend_x, legend_y), tr("覆盖数", "Coverage"), font_normal, TEXT_COLOR)
    legend_y += 26

    is_integer_map = np.issubdtype(cover.dtype, np.integer) and float(vmax).is_integer()
    if is_integer_map and vmax <= 16:
        swatch = 22
        for value in range(int(vmax) + 1):
            color = tuple(int(c) for c in values_to_colors(np.array([value]), vmax)[0])
            draw.rectangle([legend_x, legend_y, legend_x + 32, legend_y + swatch],
                           fill=color, outline=(120, 120, 120))
            _draw_text(draw, (legend_x + 42, legend_y + swatch // 2), str(value),
                       font_normal, TEXT_COLOR, anchor="lm")
            legend_y += swatch + 2
    else:
        bar_height = 220
        levels = np.linspace(0.0, vmax, bar_height)
        bar = values_to_colors(levels, vmax)[:, np.newaxis, :]
        bar = np.repeat(bar, 32, axis=1)
        image.paste(Image.fromarray(bar, mode="RGB"), (legend_x, legend_y))
        draw.rectangle([legend_x, legend_y, legend_x + 32, legend_y + bar_height],
                       outline=(120, 120, 120))
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = legend_y + int(fraction * (bar_height - 1))
            _draw_text(draw, (legend_x + 42, y), f"{fraction * vmax:g}",
                       font_normal, TEXT_COLOR, anchor="lm")
        legend_y += bar_height + 4

    legend_y += 8
    _draw_text(draw, (legend_x, legend_y), tr(f"本图最大值: {data_max:g}", f"max here: {data_max:g}"),
               font_normal, TEXT_COLOR)
    legend_y += 34

    draw.rectangle([legend_x, legend_y, legend_x + 26, legend_y + 26],
                   outline=DEFENSE_OUTLINE, width=3)
    _draw_text(draw, (legend_x + 36, legend_y + 13), tr("防御建筑", "defense"),
               font_normal, TEXT_COLOR, anchor="lm")
    legend_y += 36
    draw.rectangle([legend_x, legend_y, legend_x + 26, legend_y + 26],
                   outline=OTHER_OUTLINE, width=2)
    _draw_text(draw, (legend_x + 36, legend_y + 13), tr("其他建筑", "other bldg"),
               font_normal, TEXT_COLOR, anchor="lm")
    legend_y += 36
    draw.rectangle([legend_x + 5, legend_y + 5, legend_x + 21, legend_y + 21], fill=WALL_COLOR)
    _draw_text(draw, (legend_x + 36, legend_y + 13), tr("城墙", "wall"),
               font_normal, TEXT_COLOR, anchor="lm")

    note_text = note if has_cjk else (note_en or None)
    if note_text:
        _draw_text(draw, (16, y0 + map_px + 44), note_text, font_normal, NOTE_COLOR)

    return image


def save_image(image: Image.Image, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
