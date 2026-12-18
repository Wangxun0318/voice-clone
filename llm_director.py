"""AI 导演模块：根据用户的自然语言提示词，调用大模型生成配音台词与语气描述。

支持两种后端：
1. 本地离线阿里开源大模型（mlx-lm + Qwen2.5-Instruct，权重保存在 MyCodex/voice-clone/models/）
2. 任意 OpenAI 兼容 API（Ollama / LM Studio / 通义千问 DashScope / DeepSeek / OpenAI）
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import httpx

from engine import MODELS_DIR

LOCAL_LLM_MODELS: Dict[str, str] = {
    "阿里 Qwen2.5-3B-Instruct · 4-bit（本地离线推荐，约 1.8G）": "mlx-community/Qwen2.5-3B-Instruct-4bit",
    "阿里 Qwen2.5-7B-Instruct · 4-bit（本地高文笔，约 4.3G）": "mlx-community/Qwen2.5-7B-Instruct-4bit",
}

DEFAULT_LOCAL_LLM_LABEL = "阿里 Qwen2.5-3B-Instruct · 4-bit（本地离线推荐，约 1.8G）"
DEFAULT_LOCAL_LLM_ID = LOCAL_LLM_MODELS[DEFAULT_LOCAL_LLM_LABEL]

IDEA_QUICK_PROMPTS: Dict[str, str] = {
    "短视频口播": "写一段 25 秒左右的短视频开场白，主题是「普通人怎么用 AI 提高日常效率」，口语化、有钩子、节奏紧凑。",
    "纪录片旁白": "写一段 30 秒的纪录片风格旁白，主题是「深夜还在亮灯的城市与奔波的普通人」，沉稳克制、有画面感。",
    "情感独白": "写一段温柔治愈的晚安独白，安慰刚结束忙碌一天的人，语气柔和轻缓、有呼吸感。",
    "悬疑反转": "写一段 20 秒的悬疑故事开场，营造紧张神秘的氛围，结尾留一个让人想继续听下去的悬念。",
    "幽默吐槽": "写一段轻松幽默的吐槽台词，主题是「每次说好今晚早睡，结果凌晨两点还在刷手机」，接地气有共鸣。",
}

SYSTEM_PROMPT = """你是一位专业的配音导演和口播编剧。
用户会给你一个想法、主题、场景或一段原始草稿。你需要同时输出：
1. tone：适合朗读这段台词的自然语言语气描述（包含情绪、语速、停顿、氛围，1~2句话）。
2. script：可以直接交给配音模型朗读的纯台词正文。

严格要求：
- 只输出一个合法的 JSON 对象，格式为 {"tone": "...", "script": "..."}，不要输出任何额外解释。
- script 中只能包含要读出来的口语文字和标点，绝对不要包含括号舞台提示（如“（笑）”“【停顿】”）、角色名前缀（如“旁白：”）或 Markdown 符号（如 **、#、-）。
- 可以在 script 中适当用换行分隔语义段落，方便配音模型自然换气停顿。
- 如果用户已经给了具体台词并只要求润色或定语气，请保留原意并优化得更顺口。
"""


@dataclass
class DirectorResult:
    tone: str
    script: str
    backend: str
    elapsed: float
    raw_output: str = ""


def _parse_json_response(raw_text: str, fallback_prompt: str) -> tuple[str, str]:
    """从大模型回复中稳健提取 tone 与 script。"""
    cleaned = (raw_text or "").strip()
    # 去掉可能的 <think>...</think> 思考段
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.S).strip()

    # 尝试提取 JSON 对象
    candidates = []
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fenced:
        candidates.append(fenced.group(1))
    brace = re.search(r"\{.*\}", cleaned, flags=re.S)
    if brace:
        candidates.append(brace.group(0))
    candidates.append(cleaned)

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                tone = str(obj.get("tone", "")).strip()
                script = str(obj.get("script", "")).strip()
                if script:
                    return tone or "自然清晰、贴合语境地娓娓道来。", script
        except Exception:
            continue

    # 兜底：未能解析为 JSON 时，将清洗后的文本直接作为台词
    fallback_script = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    if not fallback_script:
        raise RuntimeError("大模型返回内容为空，请换一个提示词重试。")
    return f"贴合「{fallback_prompt[:24]}」的自然语气。", fallback_script


class LLMDirector:
    """管理本地 MLX-LM 与 OpenAI 兼容 API 的台词与语气生成。"""

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._model_id: Optional[str] = None

    @staticmethod
    def resolve_local_model(model_id: str, auto_download: bool = False) -> str:
        direct = Path(model_id)
        if direct.exists():
            return str(direct)
        local_dir = MODELS_DIR / model_id.split("/")[-1]
        if local_dir.is_dir() and (local_dir / "config.json").exists():
            return str(local_dir)
        if auto_download and "/" in model_id:
            from huggingface_hub import snapshot_download

            local_dir.mkdir(parents=True, exist_ok=True)
            print(f"[LLMDirector] 本地未找到模型，正在自动下载 {model_id} -> {local_dir} ...")
            snapshot_download(repo_id=model_id, local_dir=str(local_dir))
            return str(local_dir)
        return model_id

    @staticmethod
    def is_local_llm_downloaded(model_id: str = DEFAULT_LOCAL_LLM_ID) -> bool:
        local_dir = MODELS_DIR / model_id.split("/")[-1]
        return local_dir.is_dir() and (local_dir / "config.json").exists()

    def unload_local(self) -> None:
        """卸载本地 LLM 以释放 Apple Silicon 统一内存，供后续语音克隆使用。"""
        if self._model is not None or self._tokenizer is not None:
            self._model = None
            self._tokenizer = None
            self._model_id = None
            gc.collect()
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass

    def _generate_local_mlx(
        self,
        user_prompt: str,
        model_id: str,
        max_tokens: int = 512,
        release_after: bool = True,
    ) -> DirectorResult:
        from mlx_lm import generate, load

        resolved = self.resolve_local_model(model_id, auto_download=True)
        t0 = time.perf_counter()
        if self._model is None or self._model_id != resolved:
            self.unload_local()
            print(f"[LLMDirector] 正在加载本地大模型: {resolved} ...")
            self._model, self._tokenizer = load(resolved)
            self._model_id = resolved

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt_text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"{SYSTEM_PROMPT}\n\n用户想法：{user_prompt}\nJSON："

        raw = generate(
            self._model,
            self._tokenizer,
            prompt=prompt_text,
            max_tokens=max_tokens,
            verbose=False,
        )
        elapsed = time.perf_counter() - t0

        if release_after:
            self.unload_local()

        tone, script = _parse_json_response(raw, user_prompt)
        return DirectorResult(
            tone=tone,
            script=script,
            backend=f"本地 MLX · {Path(resolved).name}",
            elapsed=elapsed,
            raw_output=raw,
        )

    def _generate_openai_compat(
        self,
        user_prompt: str,
        base_url: str,
        api_key: str,
        model_name: str,
        max_tokens: int = 600,
    ) -> DirectorResult:
        url = (base_url or "").strip().rstrip("/")
        if not url:
            raise ValueError("请填写 OpenAI 兼容接口的 Base URL（例如 http://127.0.0.1:11434/v1）。")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"

        model = (model_name or "").strip()
        if not model:
            raise ValueError("请填写 API 模型名称（例如 qwen-plus / qwen2.5:7b / deepseek-chat）。")

        headers = {"Content-Type": "application/json"}
        eff_key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
        if eff_key:
            headers["Authorization"] = f"Bearer {eff_key}"

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.7,
            "max_tokens": max_tokens,
        }

        t0 = time.perf_counter()
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        raw = data["choices"][0]["message"]["content"]
        elapsed = time.perf_counter() - t0
        tone, script = _parse_json_response(raw, user_prompt)
        return DirectorResult(
            tone=tone,
            script=script,
            backend=f"API · {model}",
            elapsed=elapsed,
            raw_output=raw,
        )

    def direct(
        self,
        idea_prompt: str,
        backend_mode: str = "local",
        local_model_id: str = DEFAULT_LOCAL_LLM_ID,
        api_base_url: str = "",
        api_key: str = "",
        api_model: str = "",
        release_local_after: bool = True,
    ) -> DirectorResult:
        """根据用户想法提示词生成 (语气描述, 台词正文)。"""
        clean_prompt = (idea_prompt or "").strip()
        if not clean_prompt:
            raise ValueError("请先输入你想给大模型的提示词或创意想法。")

        if backend_mode == "api":
            return self._generate_openai_compat(
                user_prompt=clean_prompt,
                base_url=api_base_url or os.environ.get("OPENAI_BASE_URL", ""),
                api_key=api_key,
                model_name=api_model or os.environ.get("OPENAI_MODEL", ""),
            )
        return self._generate_local_mlx(
            user_prompt=clean_prompt,
            model_id=local_model_id or DEFAULT_LOCAL_LLM_ID,
            release_after=release_local_after,
        )
