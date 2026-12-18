"""声影 Studio — 一体化本地声音克隆、AI 提示词导演与自然语言控语气 Web UI（Qwen · MLX）。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import gradio as gr

from engine import (
    AVAILABLE_MODELS,
    CUSTOM_VOICE_SPEAKERS,
    DEFAULT_MODEL_LABEL,
    OUTPUTS_DIR,
    SUPPORTED_LANGUAGES,
    TONE_QUICK_TAGS,
    VOICES_DIR,
    VoiceCloneEngine,
    list_recent_outputs,
    list_saved_voices,
    load_saved_voice,
    save_voice_preset,
)
from llm_director import (
    DEFAULT_LOCAL_LLM_ID,
    DEFAULT_LOCAL_LLM_LABEL,
    IDEA_QUICK_PROMPTS,
    LOCAL_LLM_MODELS,
    LLMDirector,
)
from observer_ui import build_observer_tab

engine = VoiceCloneEngine()
director = LLMDirector()

STUDIO_CSS = """
:root {
  --studio-bg: #f4f5f8;
  --studio-card: #ffffff;
  --studio-border: #e5e7ef;
  --studio-text: #111827;
  --studio-muted: #6b7280;
  --studio-accent: #4f46e5;
  --studio-chip-bg: #f3f4f8;
  --studio-chip-hover: #e8eaff;
}

.gradio-container {
  background: var(--studio-bg) !important;
  max-width: 1280px !important;
  margin: 0 auto !important;
  padding: 20px 24px 36px !important;
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif !important;
}

footer { display: none !important; }

/* 顶部 Header */
.studio-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
  padding: 18px 24px;
  margin-bottom: 16px;
  background: linear-gradient(135deg, #111827 0%, #1e1b4b 58%, #312e81 100%);
  border-radius: 18px;
  color: #ffffff;
  box-shadow: 0 10px 30px rgba(17, 24, 39, 0.14);
}
.studio-brand {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.studio-title {
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #ffffff;
  margin: 0;
}
.studio-subtitle {
  font-size: 13px;
  color: rgba(255, 255, 255, 0.76);
  margin: 0;
}
.studio-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 7px 14px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.12);
  border: 1px solid rgba(255, 255, 255, 0.18);
  font-size: 12.5px;
  color: #e0e7ff;
  backdrop-filter: blur(8px);
}
.studio-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #34d399;
  box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.22);
}

/* 卡片容器 */
.studio-card {
  background: var(--studio-card) !important;
  border: 1px solid var(--studio-border) !important;
  border-radius: 16px !important;
  padding: 18px 20px !important;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03) !important;
  margin-bottom: 14px !important;
}
.ai-director-card {
  background: linear-gradient(180deg, #ffffff 0%, #f8f9ff 100%) !important;
  border: 1.5px solid #c7d2fe !important;
  border-radius: 18px !important;
  padding: 18px 22px !important;
  box-shadow: 0 6px 22px rgba(79, 70, 229, 0.08) !important;
  margin-bottom: 16px !important;
}
.card-step {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
}
.card-step-left {
  display: flex;
  align-items: center;
  gap: 9px;
}
.step-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border-radius: 8px;
  background: #eef2ff;
  color: #4f46e5;
  font-size: 12.5px;
  font-weight: 700;
}
.step-num-ai {
  background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
  color: #ffffff;
  width: auto;
  padding: 0 9px;
  font-size: 12px;
}
.step-title {
  font-size: 15.5px;
  font-weight: 650;
  color: var(--studio-text);
}
.step-hint {
  font-size: 12px;
  color: var(--studio-muted);
}

/* 快捷胶囊按钮 */
.tone-chip-row {
  gap: 8px !important;
  margin-top: 6px !important;
  margin-bottom: 6px !important;
}
.tone-chip button {
  background: var(--studio-chip-bg) !important;
  color: #374151 !important;
  border: 1px solid #e5e7eb !important;
  border-radius: 999px !important;
  font-size: 12.5px !important;
  font-weight: 500 !important;
  padding: 5px 12px !important;
  min-height: 32px !important;
  box-shadow: none !important;
  transition: all 0.16s ease !important;
}
.tone-chip button:hover {
  background: var(--studio-chip-hover) !important;
  border-color: #a5b4fc !important;
  color: #3730a3 !important;
}

/* 主生成按钮 */
.primary-clone-btn button {
  background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important;
  border: none !important;
  border-radius: 14px !important;
  color: #ffffff !important;
  font-size: 15.5px !important;
  font-weight: 650 !important;
  min-height: 48px !important;
  letter-spacing: 0.01em !important;
  box-shadow: 0 8px 20px rgba(79, 70, 229, 0.28) !important;
  transition: transform 0.14s ease, box-shadow 0.14s ease !important;
}
.primary-clone-btn button:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 12px 24px rgba(79, 70, 229, 0.36) !important;
}
.secondary-ai-btn button {
  background: #ffffff !important;
  color: #4338ca !important;
  border: 1.5px solid #a5b4fc !important;
  border-radius: 14px !important;
  font-size: 14.5px !important;
  font-weight: 600 !important;
  min-height: 48px !important;
  box-shadow: none !important;
}
.secondary-ai-btn button:hover {
  background: #eef2ff !important;
}

/* 状态反馈条 */
.status-panel {
  border-radius: 12px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  padding: 12px 14px;
  font-size: 13px;
  line-height: 1.65;
  color: #334155;
}
.status-panel strong {
  color: #0f172a;
}
.status-ok {
  border-left: 4px solid #10b981;
}
.status-err {
  border-left: 4px solid #ef4444;
  background: #fef2f2;
  color: #991b1b;
}
.script-meta {
  font-size: 12px;
  color: #6b7280;
  text-align: right;
  margin-top: -4px;
}
"""


def _render_status_html(
    title: str,
    lines: list[str],
    is_error: bool = False,
) -> str:
    cls = "status-panel status-err" if is_error else "status-panel status-ok"
    body = "<br/>".join(lines)
    return f'<div class="{cls}"><strong>{title}</strong><br/>{body}</div>'


def _format_recent_choices() -> list[str]:
    files = list_recent_outputs(limit=10)
    return [Path(f).name for f in files]


def on_script_change(text: str) -> str:
    clean = (text or "").strip()
    chars = len(clean.replace("\n", "").replace(" ", ""))
    if chars == 0:
        return '<div class="script-meta">0 字 · 预计时长 0 秒</div>'
    est_sec = max(1, round(chars / 4.2))
    return f'<div class="script-meta">{chars} 字 · 预计时长约 {est_sec} 秒</div>'


def on_select_preset(preset_name: str):
    if not preset_name or preset_name == "不使用预设":
        return gr.update(), gr.update(), _render_status_html(
            "已切换为自由上传",
            ["可直接上传或录制 3~10 秒清晰人声作为原始音频。"],
        )
    wav_path, ref_text = load_saved_voice(preset_name)
    if not wav_path:
        return gr.update(), gr.update(), _render_status_html(
            "未找到音色文件", [f"音色「{preset_name}」不存在，请点击刷新。"], is_error=True
        )
    return wav_path, ref_text, _render_status_html(
        f"已载入本地音色：{preset_name}",
        [f"音频路径：{wav_path}", f"参考文本：{ref_text or '（未填写）'}"],
    )


def on_save_preset(voice_name: str, ref_audio: Optional[str], ref_text: str):
    try:
        saved_path = save_voice_preset(voice_name, ref_audio or "", ref_text or "")
        stem = Path(saved_path).stem
        choices = ["不使用预设"] + list_saved_voices()
        return (
            gr.update(choices=choices, value=stem),
            "",
            _render_status_html(
                f"音色「{stem}」已保存",
                [f"已存入本地音色库：{saved_path}"],
            ),
        )
    except Exception as exc:
        return (
            gr.update(),
            gr.update(),
            _render_status_html("保存失败", [str(exc)], is_error=True),
        )


def on_refresh_presets():
    choices = ["不使用预设"] + list_saved_voices()
    return gr.update(choices=choices), _render_status_html(
        "本地音色库已刷新",
        [f"当前共有 {len(choices) - 1} 个已保存音色（目录：{VOICES_DIR}）。"],
    )


def on_pick_recent(filename: str):
    if not filename:
        return gr.update()
    target = OUTPUTS_DIR / filename
    if target.exists():
        return str(target)
    return gr.update()


def on_use_output_as_ref(output_audio: Optional[str], target_text: str):
    if not output_audio or not Path(output_audio).exists():
        return gr.update(), gr.update(), _render_status_html(
            "暂无可回填的成片", ["请先生成一段语音，再设为参考音频。"], is_error=True
        )
    return output_audio, (target_text or "").strip(), _render_status_html(
        "已将当前成片设为原始参考音频",
        ["参考文本已自动同步，接下来可以直接基于该音色继续克隆新台词。"],
    )


def on_ai_write_only(
    idea_prompt: str,
    llm_backend: str,
    local_llm_label: str,
    api_base_url: str,
    api_key: str,
    api_model: str,
):
    backend_mode = "api" if llm_backend == "自定义 OpenAI 兼容 API" else "local"
    local_model_id = LOCAL_LLM_MODELS.get(local_llm_label, DEFAULT_LOCAL_LLM_ID)
    try:
        dres = director.direct(
            idea_prompt=idea_prompt,
            backend_mode=backend_mode,
            local_model_id=local_model_id,
            api_base_url=api_base_url,
            api_key=api_key,
            api_model=api_model,
            release_local_after=True,
        )
        status_html = _render_status_html(
            f"AI 导演已完成创作（耗时 {dres.elapsed:.2f}s）",
            [
                f"大模型后端：{dres.backend}",
                f"已自动填入「自然语言语气描述」与「台词」，你可以直接微调，或点击下方「开始克隆并生成语音」。",
            ],
        )
        return dres.tone, dres.script, on_script_change(dres.script), status_html
    except Exception as exc:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            _render_status_html("AI 导演生成失败", [str(exc)], is_error=True),
        )


def on_generate(
    ref_audio: Optional[str],
    ref_text: str,
    tone_prompt: str,
    target_text: str,
    lang_code: str,
    auto_rhythm: bool,
    speed: float,
    pause_seconds: float,
    model_label: str,
    fallback_speaker_label: str,
    use_custom_sampling: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
):
    model_id = AVAILABLE_MODELS.get(model_label, AVAILABLE_MODELS[DEFAULT_MODEL_LABEL])
    fallback_speaker = CUSTOM_VOICE_SPEAKERS.get(fallback_speaker_label, "Vivian")
    try:
        res = engine.clone_with_tone(
            text=target_text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            tone_prompt=tone_prompt,
            model_id=model_id,
            lang_code=lang_code,
            manual_speed=speed,
            manual_pause=pause_seconds,
            auto_adjust_rhythm=auto_rhythm,
            fallback_speaker=fallback_speaker,
            temperature=temperature if use_custom_sampling else None,
            top_p=top_p if use_custom_sampling else None,
            top_k=top_k if use_custom_sampling else None,
            repetition_penalty=repetition_penalty if use_custom_sampling else None,
        )
        out_path = str(res["path"])
        recent_choices = _format_recent_choices()
        status_html = _render_status_html(
            f"生成完成 · 音频时长 {res['duration']:.1f}s（推理耗时 {res['elapsed']:.2f}s）",
            [
                f"执行模式：{res['mode']}",
                f"{res['tone_summary']}",
                f"保存路径：{out_path}",
            ],
        )
        return (
            out_path,
            status_html,
            gr.update(choices=recent_choices, value=Path(out_path).name),
        )
    except Exception as exc:
        return (
            None,
            _render_status_html("生成失败", [str(exc)], is_error=True),
            gr.update(),
        )


def on_ai_direct_and_clone(
    idea_prompt: str,
    llm_backend: str,
    local_llm_label: str,
    api_base_url: str,
    api_key: str,
    api_model: str,
    ref_audio: Optional[str],
    ref_text: str,
    lang_code: str,
    auto_rhythm: bool,
    speed: float,
    pause_seconds: float,
    model_label: str,
    fallback_speaker_label: str,
    use_custom_sampling: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
):
    backend_mode = "api" if llm_backend == "自定义 OpenAI 兼容 API" else "local"
    local_model_id = LOCAL_LLM_MODELS.get(local_llm_label, DEFAULT_LOCAL_LLM_ID)
    try:
        dres = director.direct(
            idea_prompt=idea_prompt,
            backend_mode=backend_mode,
            local_model_id=local_model_id,
            api_base_url=api_base_url,
            api_key=api_key,
            api_model=api_model,
            release_local_after=True,
        )
    except Exception as exc:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            None,
            _render_status_html("AI 导演阶段失败", [str(exc)], is_error=True),
            gr.update(),
        )

    model_id = AVAILABLE_MODELS.get(model_label, AVAILABLE_MODELS[DEFAULT_MODEL_LABEL])
    fallback_speaker = CUSTOM_VOICE_SPEAKERS.get(fallback_speaker_label, "Vivian")
    try:
        res = engine.clone_with_tone(
            text=dres.script,
            ref_audio=ref_audio,
            ref_text=ref_text,
            tone_prompt=dres.tone,
            model_id=model_id,
            lang_code=lang_code,
            manual_speed=speed,
            manual_pause=pause_seconds,
            auto_adjust_rhythm=auto_rhythm,
            fallback_speaker=fallback_speaker,
            temperature=temperature if use_custom_sampling else None,
            top_p=top_p if use_custom_sampling else None,
            top_k=top_k if use_custom_sampling else None,
            repetition_penalty=repetition_penalty if use_custom_sampling else None,
        )
        out_path = str(res["path"])
        recent_choices = _format_recent_choices()
        status_html = _render_status_html(
            f"AI 创作 + 声音克隆全部完成 · 音频 {res['duration']:.1f}s（AI {dres.elapsed:.1f}s + 克隆 {res['elapsed']:.1f}s）",
            [
                f"AI 导演：{dres.backend}",
                f"克隆模式：{res['mode']}",
                f"{res['tone_summary']}",
                f"保存路径：{out_path}",
            ],
        )
        return (
            dres.tone,
            dres.script,
            on_script_change(dres.script),
            out_path,
            status_html,
            gr.update(choices=recent_choices, value=Path(out_path).name),
        )
    except Exception as exc:
        return (
            dres.tone,
            dres.script,
            on_script_change(dres.script),
            None,
            _render_status_html("台词已生成，但声音克隆阶段失败", [str(exc)], is_error=True),
            gr.update(),
        )


def build_ui() -> gr.Blocks:
    preset_choices = ["不使用预设"] + list_saved_voices()
    recent_choices = _format_recent_choices()
    local_tts_status = VoiceCloneEngine.get_local_models_summary()
    llm_ready = " · AI 导演已就绪" if LLMDirector.is_local_llm_downloaded() else " · AI 导演按需下载"
    tag_names = list(TONE_QUICK_TAGS.keys())
    idea_names = list(IDEA_QUICK_PROMPTS.keys())

    with gr.Blocks(title="声影 Studio · 本地声音克隆工作台") as demo:
        # 顶部 Header
        gr.HTML(
            f"""
            <div class="studio-header">
              <div class="studio-brand">
                <h1 class="studio-title">声影 Studio · 本地声音克隆工作台</h1>
                <p class="studio-subtitle">阿里开源 Qwen 大模型导演 + Qwen3-TTS 语音克隆 · Apple Silicon MLX 本地部署</p>
              </div>
              <div class="studio-badge">
                <span class="studio-dot"></span>
                <span>{local_tts_status}{llm_ready}</span>
              </div>
            </div>
            """
        )

        # ==================== 增量入口：AI 观察者模式（默认折叠关闭，不影响原有流程） ====================
        with gr.Accordion("AI 观察者模式 · 人类观察站专用（里程碑一：点击展开，默认关闭）", open=False):
            build_observer_tab()

        # ==================== 顶部通栏：AI 提示词导演卡片 ====================
        with gr.Group(elem_classes=["ai-director-card"]):
            gr.HTML(
                """
                <div class="card-step">
                  <div class="card-step-left">
                    <span class="step-num step-num-ai">AI 导演</span>
                    <span class="step-title">给大模型一个想法 / 提示词，自动写台词、定语气并克隆声音</span>
                  </div>
                  <span class="step-hint">可直接跳过手动写词 · 支持本地阿里 Qwen 或自定义 API</span>
                </div>
                """
            )
            idea_input = gr.Textbox(
                label="你的想法 / 提示词",
                show_label=False,
                placeholder="例如：帮我写一段 25 秒的短视频开场白，主题是「为什么越想早睡越睡不着」，带点幽默吐槽和共鸣；或者直接贴入一段文字让 AI 帮你润色并设计语气。",
                lines=2,
            )

            idea_buttons = []
            with gr.Row(elem_classes=["tone-chip-row"]):
                for name in idea_names:
                    btn = gr.Button(f"灵感：{name}", size="sm", elem_classes=["tone-chip"])
                    idea_buttons.append((btn, IDEA_QUICK_PROMPTS[name]))

            with gr.Row():
                ai_write_btn = gr.Button(
                    "先生成台词与语气（预览可改）",
                    elem_classes=["secondary-ai-btn"],
                    scale=2,
                )
                ai_clone_btn = gr.Button(
                    "按想法一键生成并克隆声音",
                    variant="primary",
                    elem_classes=["primary-clone-btn"],
                    scale=3,
                )

            with gr.Accordion("大模型设置（默认使用本地阿里开源 Qwen2.5 · 支持切换 OpenAI 兼容 API）", open=False):
                llm_backend_radio = gr.Radio(
                    choices=["本地离线 · 阿里 Qwen (MLX)", "自定义 OpenAI 兼容 API"],
                    value="本地离线 · 阿里 Qwen (MLX)",
                    label="大模型运行方式",
                )
                local_llm_dropdown = gr.Dropdown(
                    choices=list(LOCAL_LLM_MODELS.keys()),
                    value=DEFAULT_LOCAL_LLM_LABEL,
                    label="本地大模型（权重保存在 MyCodex/voice-clone/models/，用完自动释放内存）",
                )
                with gr.Row():
                    api_base_url_input = gr.Textbox(
                        label="API Base URL（仅自定义 API 时使用）",
                        placeholder="如 https://dashscope.aliyuncs.com/compatible-mode/v1 或 http://127.0.0.1:11434/v1",
                    )
                    api_model_input = gr.Textbox(
                        label="API 模型名称",
                        placeholder="如 qwen-plus / qwen2.5:7b / deepseek-chat",
                    )
                    api_key_input = gr.Textbox(
                        label="API Key（仅当前会话有效，不落盘）",
                        type="password",
                        placeholder="本地 Ollama 可留空",
                    )

        # ==================== 主体两栏：左（音色+语气） / 右（台词+成片） ====================
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                # 卡片 1：原始音频
                with gr.Group(elem_classes=["studio-card"]):
                    gr.HTML(
                        """
                        <div class="card-step">
                          <div class="card-step-left">
                            <span class="step-num">1</span>
                            <span class="step-title">原始音频（目标音色）</span>
                          </div>
                          <span class="step-hint">3~10 秒清晰人声 · 不传则自动用文字演绎</span>
                        </div>
                        """
                    )
                    ref_audio_input = gr.Audio(
                        label="上传或麦克风录制原始音频",
                        sources=["upload", "microphone"],
                        type="filepath",
                        show_label=False,
                    )
                    ref_text_input = gr.Textbox(
                        label="原始音频对应的文字（建议填写，音色相似度更高）",
                        placeholder="填一下原始音频里原原本本说的话，例如：大家好，欢迎来到我的频道。",
                        lines=2,
                    )
                    with gr.Accordion("本地音色库（快速切换 / 保存常用音色）", open=False):
                        with gr.Row():
                            preset_dropdown = gr.Dropdown(
                                choices=preset_choices,
                                value="不使用预设",
                                label="载入已保存音色",
                                scale=4,
                            )
                            refresh_btn = gr.Button("刷新", scale=1)
                        with gr.Row():
                            save_name_input = gr.Textbox(
                                label="保存当前音色到库",
                                placeholder="例如：我的声音-日常 或 我的声音-悬疑",
                                scale=3,
                            )
                            save_preset_btn = gr.Button("保存", scale=1)

                # 卡片 2：自然语言语气描述
                with gr.Group(elem_classes=["studio-card"]):
                    gr.HTML(
                        """
                        <div class="card-step">
                          <div class="card-step-left">
                            <span class="step-num">2</span>
                            <span class="step-title">自然语言描述语气</span>
                          </div>
                          <span class="step-hint">可由上方 AI 自动填入，也可手动编辑</span>
                        </div>
                        """
                    )
                    tone_input = gr.Textbox(
                        label="语气描述",
                        show_label=False,
                        placeholder="例如：用低沉严肃、略带悬疑感的语气慢慢说，停顿感明显；或者：开心激动、语速轻快地分享好消息。",
                        lines=3,
                    )

                    chip_buttons = []
                    with gr.Row(elem_classes=["tone-chip-row"]):
                        for name in tag_names[:4]:
                            btn = gr.Button(name, size="sm", elem_classes=["tone-chip"])
                            chip_buttons.append((btn, TONE_QUICK_TAGS[name]))
                    with gr.Row(elem_classes=["tone-chip-row"]):
                        for name in tag_names[4:]:
                            btn = gr.Button(name, size="sm", elem_classes=["tone-chip"])
                            chip_buttons.append((btn, TONE_QUICK_TAGS[name]))

                    auto_rhythm_cb = gr.Checkbox(
                        label="跟随自然语言描述自动调节语速与停顿",
                        value=True,
                    )
                    with gr.Row():
                        speed_slider = gr.Slider(
                            0.7, 1.5, value=1.0, step=0.05, label="语速微调（无变调）"
                        )
                        pause_slider = gr.Slider(
                            0.0, 0.8, value=0.18, step=0.02, label="换行停顿（秒）"
                        )

            with gr.Column(scale=6):
                # 卡片 3：台词输入
                with gr.Group(elem_classes=["studio-card"]):
                    gr.HTML(
                        """
                        <div class="card-step">
                          <div class="card-step-left">
                            <span class="step-num">3</span>
                            <span class="step-title">台词正文</span>
                          </div>
                          <span class="step-hint">可由上方 AI 导演自动生成，也可直接手动输入</span>
                        </div>
                        """
                    )
                    target_text_input = gr.Textbox(
                        label="台词内容",
                        show_label=False,
                        placeholder="在这里输入台词，或直接在上方「AI 导演」输入想法自动生成...\n回车换行会自动加入呼吸停顿。",
                        lines=6,
                    )
                    script_meta_html = gr.HTML('<div class="script-meta">0 字 · 预计时长 0 秒</div>')

                    with gr.Row():
                        lang_dropdown = gr.Dropdown(
                            choices=SUPPORTED_LANGUAGES,
                            value="auto",
                            label="语言（默认自动检测）",
                            scale=2,
                        )
                        model_dropdown = gr.Dropdown(
                            choices=list(AVAILABLE_MODELS.keys()),
                            value=DEFAULT_MODEL_LABEL,
                            label="克隆模型",
                            scale=4,
                        )

                    with gr.Accordion("更多参数（无参考音频默认音色 / 高级采样）", open=False):
                        fallback_speaker_dropdown = gr.Dropdown(
                            choices=list(CUSTOM_VOICE_SPEAKERS.keys()),
                            value="Vivian（中文女声 · 清晰自然）",
                            label="未上传原始音频时的默认说话人",
                        )
                        use_custom_sampling = gr.Checkbox(
                            label="手动覆盖底层采样参数（不勾选则由语气导演自动控制）",
                            value=False,
                        )
                        with gr.Row():
                            temperature = gr.Slider(0.1, 1.5, value=0.85, step=0.05, label="Temperature")
                            top_p = gr.Slider(0.1, 1.0, value=0.94, step=0.05, label="Top-P")
                        with gr.Row():
                            top_k = gr.Slider(1, 100, value=50, step=1, label="Top-K")
                            repetition_penalty = gr.Slider(
                                1.0, 2.0, value=1.05, step=0.05, label="Repetition Penalty"
                            )

                generate_btn = gr.Button(
                    "按当前语气与台词克隆语音",
                    variant="primary",
                    elem_classes=["primary-clone-btn"],
                )

                # 卡片 4：成片试听
                with gr.Group(elem_classes=["studio-card"]):
                    gr.HTML(
                        """
                        <div class="card-step">
                          <div class="card-step-left">
                            <span class="step-num">4</span>
                            <span class="step-title">成片试听与记录</span>
                          </div>
                          <span class="step-hint">自动保存至 voice-clone/outputs/</span>
                        </div>
                        """
                    )
                    output_audio = gr.Audio(
                        label="生成的克隆语音",
                        type="filepath",
                        show_label=False,
                    )
                    status_html = gr.HTML(
                        _render_status_html(
                            "准备就绪",
                            [
                                "方式 A：在上方「AI 导演」输入想法提示词 → 一键生成台词、语气并克隆出声音。",
                                "方式 B：直接上传原始音频 → 填写语气与台词 → 点击按钮克隆。",
                                f"输出目录：{OUTPUTS_DIR}",
                            ],
                        )
                    )
                    with gr.Row():
                        recent_dropdown = gr.Dropdown(
                            choices=recent_choices,
                            value=recent_choices[0] if recent_choices else None,
                            label="最近生成的音频（切换回听）",
                            scale=3,
                        )
                        use_as_ref_btn = gr.Button("将此成片设为参考音频", scale=2)

        # ==================== 事件绑定 ====================
        for btn, prompt_text in idea_buttons:
            btn.click(fn=lambda p=prompt_text: p, inputs=[], outputs=[idea_input])

        for btn, prompt_text in chip_buttons:
            btn.click(fn=lambda p=prompt_text: p, inputs=[], outputs=[tone_input])

        target_text_input.change(
            fn=on_script_change,
            inputs=[target_text_input],
            outputs=[script_meta_html],
        )
        preset_dropdown.change(
            fn=on_select_preset,
            inputs=[preset_dropdown],
            outputs=[ref_audio_input, ref_text_input, status_html],
        )
        refresh_btn.click(
            fn=on_refresh_presets,
            inputs=[],
            outputs=[preset_dropdown, status_html],
        )
        save_preset_btn.click(
            fn=on_save_preset,
            inputs=[save_name_input, ref_audio_input, ref_text_input],
            outputs=[preset_dropdown, save_name_input, status_html],
        )
        recent_dropdown.change(
            fn=on_pick_recent,
            inputs=[recent_dropdown],
            outputs=[output_audio],
        )
        use_as_ref_btn.click(
            fn=on_use_output_as_ref,
            inputs=[output_audio, target_text_input],
            outputs=[ref_audio_input, ref_text_input, status_html],
        )

        ai_write_btn.click(
            fn=on_ai_write_only,
            inputs=[
                idea_input,
                llm_backend_radio,
                local_llm_dropdown,
                api_base_url_input,
                api_key_input,
                api_model_input,
            ],
            outputs=[tone_input, target_text_input, script_meta_html, status_html],
        )

        ai_clone_btn.click(
            fn=on_ai_direct_and_clone,
            inputs=[
                idea_input,
                llm_backend_radio,
                local_llm_dropdown,
                api_base_url_input,
                api_key_input,
                api_model_input,
                ref_audio_input,
                ref_text_input,
                lang_dropdown,
                auto_rhythm_cb,
                speed_slider,
                pause_slider,
                model_dropdown,
                fallback_speaker_dropdown,
                use_custom_sampling,
                temperature,
                top_p,
                top_k,
                repetition_penalty,
            ],
            outputs=[
                tone_input,
                target_text_input,
                script_meta_html,
                output_audio,
                status_html,
                recent_dropdown,
            ],
        )

        generate_btn.click(
            fn=on_generate,
            inputs=[
                ref_audio_input,
                ref_text_input,
                tone_input,
                target_text_input,
                lang_dropdown,
                auto_rhythm_cb,
                speed_slider,
                pause_slider,
                model_dropdown,
                fallback_speaker_dropdown,
                use_custom_sampling,
                temperature,
                top_p,
                top_k,
                repetition_penalty,
            ],
            outputs=[output_audio, status_html, recent_dropdown],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="声影 Studio — 本地声音克隆与 AI 导演 Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=7860, help="监听端口（默认 7860）")
    parser.add_argument("--share", action="store_true", help="是否生成公网临时链接")
    args = parser.parse_args()

    demo = build_ui()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=STUDIO_CSS,
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
    )


if __name__ == "__main__":
    main()
