from __future__ import annotations

import os
from pathlib import Path

DATA_ENV = "COC_VISION_DATA"


def data_dir() -> Path:
    custom = os.environ.get(DATA_ENV)
    if custom:
        return Path(custom)
    return Path(__file__).resolve().parent.parent / "data"
