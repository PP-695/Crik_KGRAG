"""Download and safely extract IPL match JSON files from Cricsheet."""
from __future__ import annotations

import zipfile
from pathlib import Path

import requests

RAW_DIR = Path(__file__).parent / "raw"
MATCHES_DIR = RAW_DIR / "matches"
ZIP_PATH = RAW_DIR / "ipl_json.zip"
URL = "https://cricsheet.org/downloads/ipl_json.zip"


def _safe_extract(zip_file: zipfile.ZipFile, target_dir: Path) -> None:
    target_root = target_dir.resolve()
    for member in zip_file.infolist():
        destination = (target_dir / member.filename).resolve()
        if not str(destination).startswith(str(target_root)):
            raise RuntimeError(f"Unsafe path in zip archive: {member.filename}")
    zip_file.extractall(target_dir)


def download() -> None:
    RAW_DIR.mkdir(exist_ok=True)

    if not ZIP_PATH.exists():
        print("Downloading IPL data from Cricsheet...")
        with requests.get(URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with ZIP_PATH.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        print(f"Downloaded {ZIP_PATH.stat().st_size / 1_000_000:.1f} MB")
    else:
        print("Zip already exists, skipping download.")

    if not MATCHES_DIR.exists() or not list(MATCHES_DIR.rglob("*.json")):
        MATCHES_DIR.mkdir(exist_ok=True)
        print("Extracting IPL JSON files...")
        with zipfile.ZipFile(ZIP_PATH) as zip_file:
            _safe_extract(zip_file, MATCHES_DIR)
    else:
        print("Match JSONs already extracted.")

    count = len(list(MATCHES_DIR.rglob("*.json")))
    print(f"Available match files: {count}")


if __name__ == "__main__":
    download()
