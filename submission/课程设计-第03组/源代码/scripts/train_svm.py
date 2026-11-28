# -*- coding: utf-8 -*-
# 本文件：SVM 训练入口，把参数转给 src/train_svm.py。

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train_svm import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
