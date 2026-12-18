# 声影 Studio · 本地声音克隆与 AI 导演工作台

基于阿里巴巴通义千问开源的 **Qwen3-TTS** 语音模型与 **Qwen2.5-Instruct** 大语言模型，采用 Apple Silicon 原生 **MLX** 框架本地离线部署。支持 **给大模型提想法 → 自动写台词与定语气 → 3~10 秒人声一步克隆**，以及 **AI 观察者模式** 等后期处理能力。

> **开箱即用**：本仓库不包含任何大模型权重文件。换一台 Apple Silicon Mac 克隆代码后，只需执行 `./start.sh`，脚本会自动创建虚拟环境、安装依赖、下载模型到项目内 `models/` 目录并启动 Web 工作台。

---

## 核心功能

- **AI 提示词导演**：输入一句想法或草稿，由本地阿里开源 `Qwen2.5-3B-Instruct`（也支持切换 Ollama / DashScope / DeepSeek 等任意 OpenAI 兼容 API）自动生成口语化台词与语气描述，支持「预览微调」或「按想法一键直接克隆」。
- **一体化声音克隆 + 自然语言语气控制**：
  - 上传或录制 **3~10 秒清晰人声**，输入自然语言语气描述（如「低沉严肃、略带悬疑感，慢慢说」或点击内置情绪胶囊），自动解析并联动控制表现力、无变调语速（`ffmpeg atempo`）、换行停顿与声学氛围。
  - 未上传原始音频时，自动切换到本地 `VoiceDesign` / `CustomVoice` 模型直接按自然语言演绎。
- **本地音色库 & 成片回填闭环**：支持把常用参考音色（或按不同情绪录制的样本）保存到 `voices/` 目录随时切换；支持将生成的成片一键设为新的参考音频。
- **AI 观察者模式**：集成专属脚本切分、DSP 声学后期处理与评测流程（`observer_ui.py`、`observer_pipeline.py`、`observer_dsp.py`）。
- **100% 本地自包含**：所有模型权重与 Hugging Face 缓存均保存在本项目的 `models/` 目录下，不污染系统全局缓存。

---

## 环境要求

- **硬件**：Apple Silicon Mac（M1 / M2 / M3 / M4 / M5，推荐 16GB 及以上统一内存）
- **系统**：macOS 13+
- **Python**：Python 3.10 及以上（推荐 3.11 ~ 3.13）
- **FFmpeg**：用于多格式音频转码（mp3/m4a/flac → 24kHz WAV）、无变调变速与 DSP 处理
  ```bash
  brew install ffmpeg
  ```

---

## 换新电脑快速启动（自动安装 + 自动下载模型）

```bash
git clone https://github.com/Wangxun0318/voice-clone.git
cd voice-clone
./start.sh
```

启动完成后，浏览器打开：**`http://127.0.0.1:7860`**

### 启动脚本常用环境变量

- **国内网络加速下载模型（推荐）**：
  ```bash
  HF_ENDPOINT=https://hf-mirror.com ./start.sh
  ```
- **仅自动下载核心 2 个模型（克隆 Base + AI 导演，约 4.5GB，更快启动）**：
  ```bash
  DOWNLOAD_PRESET=core ./start.sh
  ```
- **跳过启动前预下载（改为点击生成时按需自动下载）**：
  ```bash
  AUTO_DOWNLOAD=0 ./start.sh
  ```

---

## 命令行用法（CLI）

```bash
source .venv/bin/activate

# 1. 给大模型一个想法提示词 + 原始音频，自动写台词、定语气并一步克隆
python clone.py \
  --ref /path/to/reference.wav \
  --ref-text "这是参考音频里原原本本说的话。" \
  --idea "写一段 20 秒的悬疑风格开场白，主题是深夜收到一条来自未来的语音" \
  --lang chinese

# 2. 直接提供原始音频 + 自然语言语气 + 台词
python clone.py \
  --ref /path/to/reference.wav \
  --ref-text "这是参考音频里原原本本说的话。" \
  --tone "低沉严肃、语速偏慢，停顿感明显" \
  --text "夜幕降临，故事才刚刚开始。" \
  --lang chinese

# 3. 单独预下载指定模型到 models/ 目录
python download_model.py --preset all
```

---

## 自动下载的阿里开源模型清单（`models/`）

| 模型（Hugging Face MLX） | 体积 | 用途 |
| --- | --- | --- |
| `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` | ~2.9 GB | 核心声音克隆（上传/录制人声复刻） |
| `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit` | ~2.9 GB | 自然语言语气指令演绎（内置中英文/方言音色） |
| `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit` | ~2.9 GB | 自然语言同时定制音色与语气 |
| `mlx-community/Qwen2.5-3B-Instruct-4bit` | ~1.6 GB | AI 导演（根据想法提示词生成台词与语气，用完自动释放内存） |

---

## 项目结构

```text
voice-clone/
├── start.sh                 # 一键初始化虚拟环境、自动下载模型并启动 Web UI
├── app.py                   # 声影 Studio Gradio Web 工作台
├── engine.py                # Qwen3-TTS MLX 推理、自然语言语气导演与音频前后处理
├── llm_director.py          # 本地 Qwen2.5 (MLX) / OpenAI 兼容 API 导演模块
├── clone.py                 # 命令行一步克隆与 AI 导演工具
├── download_model.py        # 批量/单模型下载工具（保存至 models/）
├── observer_ui.py           # AI 观察者模式界面模块
├── observer_pipeline.py     # AI 观察者模式合成与编排流水线
├── observer_dsp.py          # 音频响度与声学 DSP 后处理模块
├── tests/                   # 单元测试
├── requirements.txt         # Python 依赖清单
├── models/                  # 本地模型权重与缓存目录（Git 已忽略，自动下载）
├── voices/                  # 本地保存的参考音色库（Git 已忽略）
└── outputs/                 # 自动保存的生成成片（Git 已忽略）
```

---

## 常见问题

1. **首次启动下载模型较慢怎么办？**
   使用镜像源启动：`HF_ENDPOINT=https://hf-mirror.com ./start.sh`。支持断点续传，中途断开重新执行即可。
2. **如何提升声音克隆还原度？**
   参考音频建议 **3~10 秒**、无背景音乐、吐字清晰，并尽量准确填写「原始音频对应的文字」。
3. **16GB 内存同时运行 AI 导演和声音克隆会爆内存吗？**
   不会。`llm_director.py` 在生成完台词与语气后会自动卸载本地 LLM 并清理 MLX 缓存，随后再加载 Qwen3-TTS 执行克隆。
