from __future__ import annotations

import os
from pathlib import Path

FONT_ENV = "COC_VISION_FONT"

WINDOWS_FONTS = ["msyh.ttc", "msyhbd.ttc", "simhei.ttf", "Deng.ttf", "simsun.ttc"]

ANDROID_FONT_DIRS = ["/system/fonts", "/system/font", "/product/fonts"]
ANDROID_FONTS = [
    "NotoSansCJK-Regular.ttc",
    "NotoSansSC-Regular.otf",
    "NotoSansHans-Regular.otf",
    "NotoSerifCJK-Regular.ttc",
    "DroidSansFallback.ttf",
    "DroidSansFallbackFull.ttf",
    "SourceHanSansCN-Regular.otf",
    "MiSansVF.ttf",
    "HarmonyOS_Sans_SC_Regular.ttf",
    "SysSans-Hans-Regular.ttf",
]


def candidate_font_files() -> list[Path]:
    candidates: list[Path] = []
    custom = os.environ.get(FONT_ENV)
    if custom:
        candidates.append(Path(custom))
    windows_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates += [windows_dir / name for name in WINDOWS_FONTS]
    for folder in ANDROID_FONT_DIRS:
        candidates += [Path(folder) / name for name in ANDROID_FONTS]
    existing = []
    for path in candidates:
        try:
            if path.is_file():
                existing.append(path)
        except OSError:
            continue
    return existing
