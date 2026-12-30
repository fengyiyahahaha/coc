"""Build the Android test APK from the full ZIP or the GitHub browser-upload tree."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "build" / "android-hd"
DETECTOR = "mobile_assets/detector.onnx"


def prepare_files():
    for row in (ROOT / "resources.sha256").read_text("ascii").splitlines():
        expected, name = row.split("  ", 1)
        path = ROOT / name
        if name == DETECTOR and not path.exists():
            parts = [ROOT / ("detector.onnx.%03d" % n) for n in (1, 2)]
            if not all(p.is_file() for p in parts):
                raise SystemExit("Missing detector model. Download both parts or use the full source ZIP.")
            data = b"".join(p.read_bytes() for p in parts)
            if hashlib.sha256(data).hexdigest() != expected:
                raise SystemExit("Detector parts do not match this version. Download them again.")
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
            print("Verified and joined the two detector parts.", flush=True)
        if not path.is_file():
            raise SystemExit(f"Missing file: {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"Checksum mismatch: {name}. Restore the file from the same release.")
    print("Model, image, feature and Gradle Wrapper checks passed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="restore and verify resources only")
    parser.add_argument("--offline", action="store_true", help="use the local Gradle dependency cache")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 13):
        raise SystemExit("Use Python 3.13, e.g. py -3.13 build_android.py")
    prepare_files()
    if args.check:
        return
    env = os.environ.copy()
    env.update(BUILD_PYTHON=sys.executable, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    sdk = env.get("ANDROID_HOME") or env.get("ANDROID_SDK_ROOT")
    if not sdk and os.name == "nt" and env.get("LOCALAPPDATA"):
        sdk = str(Path(env["LOCALAPPDATA"]) / "Android" / "Sdk")
    if not sdk or not (Path(sdk) / "platforms/android-35/android.jar").is_file():
        raise SystemExit("Set ANDROID_HOME to the Android SDK with platform android-35.")
    env.update(ANDROID_HOME=sdk, ANDROID_SDK_ROOT=sdk)
    if not env.get("JAVA_HOME") and not shutil.which("java"):
        raise SystemExit("Install JDK 17 and set JAVA_HOME.")
    marker = PROJECT / ".generated-by-zhenyan"
    if not PROJECT.resolve().is_relative_to(ROOT) or (PROJECT.exists() and not marker.is_file()):
        raise SystemExit(f"Expected a generated directory at {PROJECT}. Use a clean source folder.")
    PROJECT.mkdir(parents=True, exist_ok=True)
    marker.touch()
    commands = [
        [sys.executable, "-B", "tools/sync_android.py", str(PROJECT), "--force"],
        ([str(ROOT / "gradlew.bat")] if os.name == "nt" else ["sh", "./gradlew"])
        + ["-p", str(PROJECT), "--no-daemon", "--max-workers=3", "--console=plain"]
        + (["--offline"] if args.offline else []) + [":app:assembleRelease"],
    ]
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, env=env)
        if result.returncode:
            raise SystemExit(result.returncode)
    apk = PROJECT / "app/build/outputs/apk/release/app-release.apk"
    if not apk.is_file():
        raise SystemExit("Gradle finished but app-release.apk was not found.")
    print(f"APK: {apk}")


if __name__ == "__main__":
    main()
