"""仅复制本机 Python 运行时和识别所需文件，排除原始资料、研发记录和用户结果。"""
import shutil
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys

SOURCE = Path(__file__).resolve().parents[1]
DEST = SOURCE.parent / "阵眼电脑版"
ENGINE = DEST / "engine"
APP = DEST / "app"
HOME = Path(sys.base_prefix)


def copy_folder(src, dest, patterns):
    for pattern in patterns:
        for file in src.glob(pattern):
            if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc":
                target = dest / file.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)


def build():
    if not (ENGINE / "python312._pth").exists():
        assert sys.version_info[:2] == (3, 12)
        copy_folder(HOME, ENGINE, ["python.exe", "python3*.dll", "vcruntime*.dll", "LICENSE.txt",
                                   "DLLs/*.pyd", "DLLs/*.dll"])
        for package in ("numpy", "Pillow", "onnxruntime", "flatbuffers", "packaging", "protobuf"):
            for entry in distribution(package).files:
                if (".." in entry.parts or entry.is_absolute() or entry.suffix == ".pyc"
                        or entry.name in ("direct_url.json", "REQUESTED", "INSTALLER")):
                    continue
                target = ENGINE / "packages" / entry
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(entry.locate(), target)
        with ZipFile(ENGINE / "python312.zip", "w", ZIP_DEFLATED) as z:
            for file in (HOME / "Lib").rglob("*.py"):
                rel = file.relative_to(HOME / "Lib")
                if rel.parts[0] not in ("site-packages", "test", "idlelib", "turtledemo", "tkinter", "ensurepip"):
                    z.write(file, rel.as_posix())
        (ENGINE / "python312._pth").write_text("python312.zip\nDLLs\npackages\n.\n", "ascii")
    copy_folder(SOURCE, APP, ["coc_vision/**/*.py", "data/*.csv", "data/*.json", "data/*.npz",
                              "mobile_assets/*.onnx", "mobile_assets/detector.json", "LICENSE", "NOTICE.md",
                              "tools/skin_review.py", "tools/skin_review.html"])
    launcher = (SOURCE / "tools/review.cmd").read_text("ascii")
    (DEST / "打开阵眼.cmd").write_text(launcher, "ascii", newline="\r\n")
    baseline = launcher.replace('"%~1"', '--original "%~1"')
    (DEST / "原版对照.cmd").write_text(baseline, "ascii", newline="\r\n")
    shutil.copyfile(SOURCE / "tools/使用说明.txt", DEST / "使用说明.txt")
    print("电脑版文件已更新", DEST)


if __name__ == "__main__":
    build()
