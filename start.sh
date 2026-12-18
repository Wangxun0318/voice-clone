#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export HF_HOME="$SCRIPT_DIR/models/.hf_cache"
export HF_HUB_CACHE="$SCRIPT_DIR/models/.hf_cache/hub"

# 1. 查找 Python 3.10+
pick_python() {
  for bin in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$bin" >/dev/null 2>&1; then
      if "$bin" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        command -v "$bin"
        return 0
      fi
    fi
  done
  return 1
}

# 2. 首次运行自动创建虚拟环境并安装依赖
if [ ! -d ".venv" ]; then
  PY_BIN="$(pick_python || true)"
  if [ -z "$PY_BIN" ]; then
    echo "[错误] 未找到 Python 3.10 及以上版本，请先安装（例如：brew install python@3.13）。"
    exit 1
  fi
  echo "[初始化] 使用 $PY_BIN 创建虚拟环境 .venv ..."
  "$PY_BIN" -m venv .venv
  source ".venv/bin/activate"
  echo "[初始化] 正在安装项目依赖（requirements.txt）..."
  pip install --upgrade pip
  pip install -r requirements.txt
else
  source ".venv/bin/activate"
fi

# 3. 检查 ffmpeg（用于多格式参考音频转码、无变调语速调节与 DSP 后期处理）
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[提示] 未检测到 ffmpeg。建议执行 'brew install ffmpeg' 以支持 mp3/m4a 转码与语速/后期处理。"
fi

# 4. 自动下载缺失的大模型到本项目 models/ 目录（可通过 AUTO_DOWNLOAD=0 跳过）
mkdir -p models voices outputs
if [ "${AUTO_DOWNLOAD:-1}" != "0" ]; then
  PRESET="${DOWNLOAD_PRESET:-all}"
  echo "[模型检查] 正在校验本地模型（预设：$PRESET，已存在将自动跳过）..."
  echo "[提示] 国内网络如下载较慢，可使用：HF_ENDPOINT=https://hf-mirror.com ./start.sh"
  python download_model.py --preset "$PRESET"
fi

echo ""
echo "正在启动 声影 Studio 本地声音克隆工作台（http://127.0.0.1:7860）..."
exec python app.py "$@"
