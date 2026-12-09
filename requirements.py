import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

REQUIRED_PACKAGES = [
    "streamlit",
    "edge-tts",
    "moviepy",
    "pillow",
    "numpy",
    "instagrapi",
    "requests",
]

IMPORT_NAME_MAP = {
    "edge-tts": "edge_tts",
    "pillow": "PIL",
}


def is_installed(package_name: str) -> bool:
    module_name = IMPORT_NAME_MAP.get(package_name, package_name.replace("-", "_"))
    return importlib.util.find_spec(module_name) is not None


def install_missing(packages: list[str]) -> bool:
    missing = [pkg for pkg in packages if not is_installed(pkg)]
    if not missing:
        print("All required Python packages are already installed.")
        return True

    print(f"Installing missing packages: {', '.join(missing)}")
    cmd = [sys.executable, "-m", "pip", "install", *missing]
    result = subprocess.run(cmd, check=False)
    return result.returncode == 0


def check_runtime_environment() -> None:
    print("\n--- Runtime Environment Check ---")

    # 1. FFmpeg check (system FFmpeg or imageio_ffmpeg binary)
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        try:
            import imageio_ffmpeg

            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_path = None

    if ffmpeg_path:
        print(f"[OK] FFmpeg found: {ffmpeg_path}")
    else:
        print("[WARN] FFmpeg not found. Install FFmpeg or `imageio-ffmpeg` for video export.")

    # 2. Bold font check for Pillow captions
    font_candidates = [
        "arialbd.ttf",
        "Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    found_font = next((p for p in font_candidates if Path(p).exists()), None)
    if found_font:
        print(f"[OK] Bold font found: {found_font}")
    else:
        print("[INFO] No system bold TTF matched directly; Pillow will fall back to default font.")

    # 3. Optional Instagram session file check
    session_file = Path("ig_session.json")
    if session_file.exists():
        print(f"[OK] Instagram session file exists: {session_file.resolve()}")
    else:
        print("[INFO] No ig_session.json yet (will be created after first login).")


def main() -> None:
    auto_install = "--check-only" not in sys.argv
    if auto_install:
        ok = install_missing(REQUIRED_PACKAGES)
        if not ok:
            print("[ERROR] Package installation failed.")
            sys.exit(1)
    else:
        missing = [pkg for pkg in REQUIRED_PACKAGES if not is_installed(pkg)]
        if missing:
            print(f"[MISSING] {', '.join(missing)}")
            sys.exit(1)
        print("[OK] All Python packages present.")

    check_runtime_environment()
    print("\nReady to run: streamlit run app.py")


if __name__ == "__main__":
    main()
