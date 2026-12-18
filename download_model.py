"""将阿里开源 Qwen 系列 MLX 模型权重自动下载到项目本地 models/ 目录。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from huggingface_hub import snapshot_download

from engine import (
    DEFAULT_CUSTOM_VOICE_ID,
    DEFAULT_MODEL_ID,
    DEFAULT_VOICE_DESIGN_ID,
    MODELS_DIR,
)
from llm_director import DEFAULT_LOCAL_LLM_ID

PRESETS = {
    "core": [
        DEFAULT_MODEL_ID,
        DEFAULT_LOCAL_LLM_ID,
    ],
    "all": [
        DEFAULT_MODEL_ID,
        DEFAULT_CUSTOM_VOICE_ID,
        DEFAULT_VOICE_DESIGN_ID,
        DEFAULT_LOCAL_LLM_ID,
    ],
}


def is_downloaded(repo_id: str) -> bool:
    local_dir = MODELS_DIR / repo_id.split("/")[-1]
    return local_dir.is_dir() and (local_dir / "config.json").exists()


def download(repo_id: str, force: bool = False) -> Path:
    local_dir = MODELS_DIR / repo_id.split("/")[-1]
    if not force and is_downloaded(repo_id):
        print(f"[Download] 已存在本地模型，跳过: {local_dir}")
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Download] 开始下载模型: {repo_id}")
    print(f"[Download] 本地保存路径: {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
    )
    print(f"[Download] 下载完成: {local_dir}")
    return local_dir


def download_many(repo_ids: List[str], force: bool = False) -> None:
    total = len(repo_ids)
    for idx, repo_id in enumerate(repo_ids, start=1):
        print(f"\n[Download] ({idx}/{total}) 处理模型: {repo_id}")
        download(repo_id, force=force)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="下载阿里开源 Qwen3-TTS 与 Qwen2.5 MLX 模型到本地 models/ 目录"
    )
    parser.add_argument(
        "--preset",
        choices=["core", "all"],
        default=None,
        help="批量下载预设：core=声音克隆+AI导演，all=全部4个本地模型",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"下载单个指定 Hugging Face 模型 ID（不填且未指定 --preset 时默认下载 {DEFAULT_MODEL_ID}）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新校验并下载已有模型",
    )
    args = parser.parse_args()

    if args.preset:
        download_many(PRESETS[args.preset], force=args.force)
    else:
        download(args.model or DEFAULT_MODEL_ID, force=args.force)


if __name__ == "__main__":
    main()
