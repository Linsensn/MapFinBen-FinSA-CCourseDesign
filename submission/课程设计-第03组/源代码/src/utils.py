"""配套 · 命令行入口
文件：src/utils.py

通用小函数集合：set_seed 固定随机性，json_dump/load 读写 JSON，ensure_dir 创建目录，assert_under 检查路径安全，git_commit 获取版本号，utc_now 获取当前时间。
被所有训练与评估脚本调用；本文件不含业务逻辑。

用法：
  from src.utils import set_seed, json_dump, ensure_dir

输出：无直接文件输出，返回相应对象。
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    except Exception:
        # 只跑数据脚本时没有 torch，也不影响
        pass


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_dump(data: Any, path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git_commit(short: bool = True) -> str:
    try:
        args = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
        return subprocess.check_output(args, cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def assert_under(path: str | Path, parent: str | Path) -> Path:
    # 删除输出目录前先确认它确实在 results 下面
    path = Path(path).resolve()
    parent = Path(parent).resolve()
    if path != parent and parent not in path.parents:
        raise ValueError(f"拒绝操作目录外的路径：{parent} -> {path}")
    return path
