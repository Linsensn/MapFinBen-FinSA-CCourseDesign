"""Download the public MapFinSA train/valid files and verify their SHA-256.

The official test split is not published in the MapFinBen repository at the
time of this course project.  This script therefore downloads only the two
public files and never fabricates a test set.

Usage:
    python data/download.py
    python data/download.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Dict

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "raw"

SOURCES: Dict[str, Dict[str, str]] = {
    "MapFinSA_train.json": {
        "url": "https://raw.githubusercontent.com/HgITSE/MapFinBen/main/data/MapFinSA/MapFinSA_train.json",
        "sha256": "29201e3f62494e6575c66ada4318866cbc72100eb42773b322e91d8ef94d90d5",
        "size": "12530815",
    },
    "MapFinSA_valid.json": {
        "url": "https://raw.githubusercontent.com/HgITSE/MapFinBen/main/data/MapFinSA/MapFinSA_valid.json",
        "sha256": "9921892e7dc8fe1dc2ffc78f54e0092ce0155f3d17eb0c90c1df5656a82cfa24",
        "size": "793687",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(name: str, meta: Dict[str, str], out_dir: Path, force: bool) -> Path:
    out_path = out_dir / name
    expected = meta["sha256"]
    if out_path.exists() and not force:
        actual = sha256_file(out_path)
        if actual == expected:
            print(f"[skip] {name}: already present, sha256 ok")
            return out_path
        print(f"[warn] {name}: hash mismatch, re-downloading")
        out_path.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_suffix(out_path.suffix + ".part")
    print(f"[get ] {name} <- {meta['url']}")
    with requests.get(meta["url"], stream=True, timeout=120) as response:
        response.raise_for_status()
        with part_path.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    actual = sha256_file(part_path)
    if actual != expected:
        part_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{name}: sha256 mismatch\nexpected {expected}\nactual   {actual}"
        )
    part_path.replace(out_path)
    print(f"[ok  ] {name}: {out_path.stat().st_size} bytes, sha256 {actual}")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true", help="re-download even if hash matches")
    args = parser.parse_args(argv)

    for name, meta in SOURCES.items():
        download_one(name, meta, args.out_dir, args.force)
    print("All public MapFinSA files are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
