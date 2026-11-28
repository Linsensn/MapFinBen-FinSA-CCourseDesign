"""Print the project environment and fail fast if a required package is missing."""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

REQUIRED = [
    "torch",
    "transformers",
    "sklearn",
    "pandas",
    "numpy",
    "matplotlib",
    "seaborn",
    "yaml",
    "scipy",
    "joblib",
    "requests",
]

# Demo and optional word-level SVM features are installed in later milestones.
OPTIONAL = ["gradio", "jieba"]


def main() -> int:
    print(f"python: {sys.version.split()[0]} ({sys.executable})")
    print(f"platform: {platform.platform()}")
    missing = []
    for name in REQUIRED:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "ok")
            print(f"{name:12s} {version}")
        except Exception as exc:  # noqa: BLE001 - report the actual import error
            missing.append(name)
            print(f"{name:12s} MISSING ({type(exc).__name__}: {exc})")

    for name in OPTIONAL:
        try:
            module = importlib.import_module(name)
            print(f"{name:12s} {getattr(module, '__version__', 'ok')} (optional)")
        except Exception as exc:  # noqa: BLE001
            print(f"{name:12s} not installed (optional): {type(exc).__name__}")

    try:
        import torch

        print(f"cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda version: {torch.version.cuda}")
            print(f"gpu: {torch.cuda.get_device_name(0)}")
    except Exception as exc:  # noqa: BLE001
        print(f"torch cuda check failed: {exc}")

    root = Path(__file__).resolve().parents[1]
    print(f"repo: {root}")
    print(f"data card exists: {(root / 'data' / 'data_card.json').exists()}")
    if missing:
        print("MISSING PACKAGES: " + ", ".join(missing))
        return 1
    print("environment OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
