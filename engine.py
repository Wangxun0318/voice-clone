"""基于阿里开源 Qwen3-TTS (MLX) 的本地声音克隆与自然语言语气导演引擎。"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent
VOICES_DIR = BASE_DIR / "voices"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
HF_CACHE_DIR = MODELS_DIR / ".hf_cache"

VOICES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 确保所有 Hugging Face 模型与缓存默认保存在 MyCodex/voice-clone/models 下
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))

# 声音克隆模型（Base）
AVAILABLE_MODELS: Dict[str, str] = {
    "Qwen3-TTS 1.7B Base · 8-bit（推荐，已本地就绪）": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
    "Qwen3-TTS 1.7B Base · bf16（全精度）": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
    "Qwen3-TTS 0.6B Base · bf16（轻量极速）": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16",
}

# 文字控语气模型（CustomVoice）
CUSTOM_VOICE_MODELS: Dict[str, str] = {
    "Qwen3-TTS 1.7B CustomVoice · 8-bit（已本地就绪）": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
    "Qwen3-TTS 1.7B CustomVoice · bf16": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
}

# 文字定制音色+语气模型（VoiceDesign）
VOICE_DESIGN_MODELS: Dict[str, str] = {
    "Qwen3-TTS 1.7B VoiceDesign · 8-bit（已本地就绪）": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit",
    "Qwen3-TTS 1.7B VoiceDesign · bf16": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
}

DEFAULT_MODEL_LABEL = "Qwen3-TTS 1.7B Base · 8-bit（推荐，已本地就绪）"
DEFAULT_MODEL_ID = AVAILABLE_MODELS[DEFAULT_MODEL_LABEL]
DEFAULT_CUSTOM_VOICE_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
DEFAULT_VOICE_DESIGN_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"

CUSTOM_VOICE_SPEAKERS: Dict[str, str] = {
    "Vivian（中文女声 · 清晰自然）": "Vivian",
    "Serena（中文女声 · 温柔知性）": "Serena",
    "Uncle_Fu（中文男声 · 沉稳大叔）": "Uncle_Fu",
    "Dylan（中文男声 · 北京腔）": "Dylan",
    "Eric（中文男声 · 四川话）": "Eric",
    "Ryan（英文男声）": "Ryan",
    "Aiden（英文男声）": "Aiden",
}

# 快捷语气胶囊模板
TONE_QUICK_TAGS: Dict[str, str] = {
    "自然对话": "自然松弛、吐字清晰，像面对面聊天一样娓娓道来。",
    "沉稳纪录片": "低沉克制、沉稳有质感，语速偏慢，带纪录片旁白感。",
    "开心激动": "开心热情、语调轻快上扬，富有感染力和兴奋感。",
    "悬疑神秘": "压低声音、略带神秘与悬念，语速放慢，停顿感明显。",
    "温柔治愈": "温柔轻缓、亲切柔和，语速舒缓，带着安抚与暖意。",
    "干脆口播": "节奏紧凑、干脆利落、重音清晰，适合短视频口播解说。",
    "悲伤低落": "低落缓慢、带着一丝遗憾与叹息感，停顿更长。",
    "轻声耳语": "贴近麦克风的轻柔耳语感，克制安静、语速偏慢。",
}

SUPPORTED_LANGUAGES: List[str] = [
    "auto",
    "chinese",
    "english",
    "japanese",
    "korean",
    "french",
    "german",
    "spanish",
    "russian",
    "italian",
    "portuguese",
]


@dataclass
class TonePlan:
    """自然语言语气描述解析出的声学与节奏控制方案。"""

    label: str
    temperature: Optional[float]
    top_p: Optional[float]
    top_k: Optional[int]
    repetition_penalty: Optional[float]
    speed: float
    pause_seconds: float
    audio_filter: Optional[str] = None
    summary: str = ""


def parse_tone_instruction(
    tone_prompt: str,
    manual_speed: Optional[float] = None,
    manual_pause: Optional[float] = None,
    auto_adjust_rhythm: bool = True,
) -> TonePlan:
    """将自然语言语气描述解析为克隆模型可用的表现力、语速、停顿与轻微声学滤波参数。"""
    text = (tone_prompt or "").strip()
    lower = text.lower()

    # 默认自然均衡参数
    label = "自然标准"
    temp: Optional[float] = 0.85
    top_p: Optional[float] = 0.94
    top_k: Optional[int] = 50
    rep: Optional[float] = 1.05
    speed = 1.0
    pause = 0.18
    audio_filter: Optional[str] = None

    if not text:
        eff_speed = manual_speed if manual_speed is not None else 1.0
        eff_pause = manual_pause if manual_pause is not None else 0.18
        return TonePlan(
            label="原声忠实复刻",
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=None,
            speed=eff_speed,
            pause_seconds=eff_pause,
            audio_filter=None,
            summary=f"忠实复刻参考音频原语气 · 语速 {eff_speed:.2f}x · 停顿 {eff_pause:.2f}s",
        )

    # 1. 情绪与能量维度识别
    if any(k in lower for k in ["激动", "兴奋", "开心", "热情", "欢快", "活泼", "惊喜", "高昂", "excited", "happy"]):
        label = "热情活泼"
        temp, top_p, top_k, rep = 1.12, 0.97, 70, 1.03
        speed = 1.06
        pause = 0.14
    elif any(k in lower for k in ["悬疑", "神秘", "紧张", "恐怖", "阴沉", "压低", "suspense", "mysterious"]):
        label = "悬疑神秘"
        temp, top_p, top_k, rep = 0.62, 0.86, 35, 1.08
        speed = 0.90
        pause = 0.34
        audio_filter = "lowshelf=g=2.5:f=180,highshelf=g=-2:f=5500"
    elif any(k in lower for k in ["悲伤", "低落", "难过", "伤感", "哭腔", "叹息", "沮丧", "sad"]):
        label = "悲伤低落"
        temp, top_p, top_k, rep = 0.68, 0.88, 35, 1.07
        speed = 0.88
        pause = 0.38
        audio_filter = "highshelf=g=-2.5:f=5000"
    elif any(k in lower for k in ["严肃", "沉稳", "纪录片", "权威", "克制", "冷静", "播报", "新闻", "专业", "serious", "calm"]):
        label = "沉稳克制"
        temp, top_p, top_k, rep = 0.56, 0.85, 30, 1.08
        speed = 0.95
        pause = 0.24
    elif any(k in lower for k in ["耳语", "悄悄", "轻声", "小声", "whisper"]):
        label = "轻声耳语"
        temp, top_p, top_k, rep = 0.65, 0.88, 35, 1.06
        speed = 0.91
        pause = 0.28
        audio_filter = "highpass=f=120,lowpass=f=6500,volume=0.82"
    elif any(k in lower for k in ["温柔", "治愈", "轻缓", "柔和", "亲切", "暖意", "舒缓", "gentle", "warm"]):
        label = "温柔舒缓"
        temp, top_p, top_k, rep = 0.78, 0.92, 45, 1.05
        speed = 0.94
        pause = 0.24
    elif any(k in lower for k in ["口播", "干脆", "利落", "吐槽", "犀利", "紧凑", "带货", "演讲"]):
        label = "干脆利落"
        temp, top_p, top_k, rep = 0.98, 0.95, 55, 1.05
        speed = 1.08
        pause = 0.12
    elif any(k in lower for k in ["愤怒", "生气", "严厉", "质问", "angry"]):
        label = "强烈有力"
        temp, top_p, top_k, rep = 1.10, 0.96, 65, 1.04
        speed = 1.05
        pause = 0.16

    # 2. 显式语速关键词微调
    if any(k in lower for k in ["很慢", "极慢", "非常慢", "慢慢说", "放慢", "缓慢"]):
        speed = min(speed, 0.88)
    elif any(k in lower for k in ["偏慢", "稍慢", "慢一点", "舒缓"]):
        speed = min(speed, 0.93)
    elif any(k in lower for k in ["很快", "飞快", "极快", "急促"]):
        speed = max(speed, 1.15)
    elif any(k in lower for k in ["偏快", "稍快", "轻快", "紧凑", "快一点"]):
        speed = max(speed, 1.07)

    # 3. 显式停顿关键词微调
    if any(k in lower for k in ["停顿感强", "停顿明显", "多停顿", "停顿更长", "留白"]):
        pause = max(pause, 0.36)
    elif any(k in lower for k in ["不停顿", "紧凑", "连贯", "一气呵成"]):
        pause = min(pause, 0.10)

    # 若用户关闭自动节奏或手动调整了滑块，则尊重手动值
    eff_speed = speed if auto_adjust_rhythm else (manual_speed if manual_speed is not None else 1.0)
    eff_pause = pause if auto_adjust_rhythm else (manual_pause if manual_pause is not None else 0.18)

    # 如果用户开启了自动节奏但手动把语速滑块拉离了 1.0，则叠加乘积微调
    if auto_adjust_rhythm and manual_speed is not None and abs(manual_speed - 1.0) > 1e-3:
        eff_speed = max(0.7, min(1.5, round(eff_speed * manual_speed, 2)))

    summary = (
        f"语气导演已解析：{label} · 表现力 T={temp:.2f} · "
        f"语速 {eff_speed:.2f}x · 段间停顿 {eff_pause:.2f}s"
    )
    return TonePlan(
        label=label,
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=rep,
        speed=eff_speed,
        pause_seconds=eff_pause,
        audio_filter=audio_filter,
        summary=summary,
    )


class VoiceCloneEngine:
    """管理 Qwen3-TTS MLX 模型加载、音频预处理与一体化声音克隆推理。"""

    def __init__(self) -> None:
        self._model = None
        self._model_id: Optional[str] = None

    @property
    def current_model_id(self) -> Optional[str]:
        return self._model_id

    @staticmethod
    def resolve_model_path(model_id: str, auto_download: bool = False) -> str:
        """优先返回本地 models/ 目录中已下载的模型路径；若 auto_download=True 则自动下载到 models/。"""
        direct_path = Path(model_id)
        if direct_path.exists():
            return str(direct_path)
        local_dir = MODELS_DIR / model_id.split("/")[-1]
        if local_dir.is_dir() and (local_dir / "config.json").exists():
            return str(local_dir)
        if auto_download and "/" in model_id:
            from huggingface_hub import snapshot_download

            local_dir.mkdir(parents=True, exist_ok=True)
            print(f"[VoiceClone] 本地未找到模型，正在自动下载 {model_id} -> {local_dir} ...")
            snapshot_download(repo_id=model_id, local_dir=str(local_dir))
            return str(local_dir)
        return model_id

    @staticmethod
    def is_model_downloaded(model_id: str) -> bool:
        local_dir = MODELS_DIR / model_id.split("/")[-1]
        return local_dir.is_dir() and (local_dir / "config.json").exists()

    @classmethod
    def get_local_models_summary(cls) -> str:
        checks = [
            ("克隆 Base", DEFAULT_MODEL_ID),
            ("控语气 CustomVoice", DEFAULT_CUSTOM_VOICE_ID),
            ("捏音色 VoiceDesign", DEFAULT_VOICE_DESIGN_ID),
        ]
        ready = [name for name, mid in checks if cls.is_model_downloaded(mid)]
        if ready:
            return "本地离线就绪：" + " · ".join(ready)
        return "待下载模型（将自动下载至 models/ 目录）"

    def load(self, model_id: str):
        """按需加载模型；若本地不存在则自动下载到 models/，切换模型时释放旧模型。"""
        resolved_path = self.resolve_model_path(model_id, auto_download=True)
        if self._model is not None and self._model_id == resolved_path:
            return self._model

        if self._model is not None:
            self._model = None
            self._model_id = None
            gc.collect()
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass

        from mlx_audio.tts.utils import load_model

        print(f"[VoiceClone] 正在加载模型: {resolved_path} ...")
        t0 = time.perf_counter()
        self._model = load_model(resolved_path)
        self._model_id = resolved_path
        print(f"[VoiceClone] 模型加载完成，耗时 {time.perf_counter() - t0:.2f}s")
        return self._model

    @staticmethod
    def _find_ffmpeg() -> Optional[str]:
        ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        return ffmpeg_bin if Path(ffmpeg_bin).exists() else None

    @classmethod
    def preprocess_reference_audio(cls, input_path: str) -> str:
        """使用 ffmpeg 将任意格式参考音频统一转换为 24kHz 单声道 16-bit WAV。"""
        src = Path(input_path)
        if not src.exists():
            raise FileNotFoundError(f"找不到参考音频文件: {input_path}")

        ffmpeg_bin = cls._find_ffmpeg()
        if not ffmpeg_bin:
            return str(src)

        tmp_fd, tmp_wav = tempfile.mkstemp(prefix="qwen3_ref_", suffix=".wav")
        os.close(tmp_fd)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-sample_fmt",
            "s16",
            tmp_wav,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)
            raise RuntimeError(f"参考音频转码失败: {result.stderr.strip()}")
        return tmp_wav

    @classmethod
    def postprocess_audio(
        cls,
        wav_path: str,
        speed: float = 1.0,
        audio_filter: Optional[str] = None,
    ) -> None:
        """使用 ffmpeg 进行无变调语速调节与轻微声学氛围滤波。"""
        filters: List[str] = []
        if speed is not None and abs(speed - 1.0) >= 1e-3:
            clamped = max(0.5, min(2.0, float(speed)))
            filters.append(f"atempo={clamped:.3f}")
        if audio_filter:
            filters.append(audio_filter)
        if not filters:
            return

        ffmpeg_bin = cls._find_ffmpeg()
        if not ffmpeg_bin:
            return

        tmp_fd, tmp_out = tempfile.mkstemp(prefix="qwen3_post_", suffix=".wav")
        os.close(tmp_fd)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            wav_path,
            "-filter:a",
            ",".join(filters),
            tmp_out,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and os.path.exists(tmp_out):
            shutil.move(tmp_out, wav_path)
        else:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)

    @staticmethod
    def _collect_and_save(
        results_iter,
        prefix: str,
        pause_seconds: float = 0.18,
        speed: float = 1.0,
        audio_filter: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> Tuple[str, int, float]:
        segments: List[np.ndarray] = []
        sample_rate = 24000
        for result in results_iter:
            audio_np = np.asarray(result.audio, dtype=np.float32).squeeze()
            if audio_np.size > 0:
                segments.append(audio_np)
            if getattr(result, "sample_rate", None):
                sample_rate = int(result.sample_rate)

        if not segments:
            raise RuntimeError("模型未生成有效音频，请检查参考音频和输入台词。")

        if len(segments) > 1:
            pause = max(0.0, float(pause_seconds))
            silence = np.zeros(int(sample_rate * pause), dtype=np.float32)
            joined: List[np.ndarray] = []
            for idx, seg in enumerate(segments):
                joined.append(seg)
                if idx < len(segments) - 1 and silence.size > 0:
                    joined.append(silence)
            full_audio = np.concatenate(joined, axis=0)
        else:
            full_audio = segments[0]

        if output_path:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = OUTPUTS_DIR / f"{prefix}_{ts}.wav"

        sf.write(str(out_file), full_audio, sample_rate)
        VoiceCloneEngine.postprocess_audio(str(out_file), speed=speed, audio_filter=audio_filter)

        info = sf.info(str(out_file))
        duration = float(info.duration)
        return str(out_file), sample_rate, duration

    def clone_with_tone(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        tone_prompt: str = "",
        model_id: str = DEFAULT_MODEL_ID,
        lang_code: str = "auto",
        manual_speed: float = 1.0,
        manual_pause: float = 0.18,
        auto_adjust_rhythm: bool = True,
        fallback_speaker: str = "Vivian",
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        output_path: Optional[str] = None,
    ) -> Dict[str, object]:
        """一体化入口：
        - 提供原始音频：使用 Base 模型克隆音色 + 自然语言语气导演自动控制表现力、语速、停顿与声学氛围。
        - 未提供原始音频：自动使用 VoiceDesign（有完整音色语气描述时）或 CustomVoice 按自然语言直接演绎。
        """
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("请输入需要朗读的台词内容。")

        clean_tone = (tone_prompt or "").strip()
        plan = parse_tone_instruction(
            clean_tone,
            manual_speed=manual_speed,
            manual_pause=manual_pause,
            auto_adjust_rhythm=auto_adjust_rhythm,
        )

        # 情况 1：提供了原始音频 -> 声音克隆 + 自然语言语气导演
        if ref_audio:
            model = self.load(model_id)
            prepared_ref = self.preprocess_reference_audio(ref_audio)
            is_temp_ref = prepared_ref != str(Path(ref_audio))
            try:
                t0 = time.perf_counter()
                gen_kwargs: Dict[str, object] = {
                    "text": clean_text,
                    "ref_audio": prepared_ref,
                    "lang_code": lang_code or "auto",
                }
                clean_ref_text = (ref_text or "").strip()
                if clean_ref_text:
                    gen_kwargs["ref_text"] = clean_ref_text

                eff_temp = temperature if temperature is not None else plan.temperature
                eff_top_p = top_p if top_p is not None else plan.top_p
                eff_top_k = top_k if top_k is not None else plan.top_k
                eff_rep = repetition_penalty if repetition_penalty is not None else plan.repetition_penalty

                if eff_temp is not None:
                    gen_kwargs["temperature"] = float(eff_temp)
                if eff_top_p is not None:
                    gen_kwargs["top_p"] = float(eff_top_p)
                if eff_top_k is not None:
                    gen_kwargs["top_k"] = int(eff_top_k)
                if eff_rep is not None:
                    gen_kwargs["repetition_penalty"] = float(eff_rep)

                out_file, sr, duration = self._collect_and_save(
                    model.generate(**gen_kwargs),
                    prefix="clone",
                    pause_seconds=plan.pause_seconds,
                    speed=plan.speed,
                    audio_filter=plan.audio_filter,
                    output_path=output_path,
                )
                elapsed = time.perf_counter() - t0
                return {
                    "path": out_file,
                    "sample_rate": sr,
                    "duration": duration,
                    "elapsed": elapsed,
                    "mode": "声音克隆 + 自然语言语气导演",
                    "model": self.current_model_id,
                    "tone_summary": plan.summary,
                }
            finally:
                if is_temp_ref and os.path.exists(prepared_ref):
                    try:
                        os.remove(prepared_ref)
                    except OSError:
                        pass

        # 情况 2：未提供原始音频 -> 自动使用 VoiceDesign / CustomVoice 按自然语言描述演绎
        looks_like_voice_design = bool(
            clean_tone
            and re.search(r"(男声|女声|大叔|少年|少女|童声|老人|磁性|御姐|萝莉|声线|音色|voice|male|female)", clean_tone, re.I)
        )
        t0 = time.perf_counter()
        if looks_like_voice_design:
            model = self.load(DEFAULT_VOICE_DESIGN_ID)
            gen_kwargs = {
                "text": clean_text,
                "instruct": clean_tone,
                "lang_code": lang_code or "auto",
            }
            mode_label = "文字定制音色与语气（VoiceDesign）"
            prefix = "design"
        else:
            model = self.load(DEFAULT_CUSTOM_VOICE_ID)
            gen_kwargs = {
                "text": clean_text,
                "voice": fallback_speaker or "Vivian",
                "lang_code": lang_code or "auto",
            }
            if clean_tone:
                gen_kwargs["instruct"] = clean_tone
            mode_label = f"自然语言语气演绎（CustomVoice · {fallback_speaker}）"
            prefix = "tone"

        out_file, sr, duration = self._collect_and_save(
            model.generate(**gen_kwargs),
            prefix=prefix,
            pause_seconds=manual_pause,
            speed=manual_speed,
            output_path=output_path,
        )
        elapsed = time.perf_counter() - t0
        return {
            "path": out_file,
            "sample_rate": sr,
            "duration": duration,
            "elapsed": elapsed,
            "mode": mode_label,
            "model": self.current_model_id,
            "tone_summary": f"自然语言指令直驱：{clean_tone or '默认自然语气'} · 语速 {manual_speed:.2f}x",
        }


def list_saved_voices() -> List[str]:
    """列出 voices/ 目录中已保存的音色名称。"""
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    return [wav.stem for wav in sorted(VOICES_DIR.glob("*.wav"))]


def list_recent_outputs(limit: int = 8) -> List[str]:
    """列出最近生成的音频文件路径（按时间倒序）。"""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(OUTPUTS_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p) for p in files[:limit]]


def load_saved_voice(name: str) -> Tuple[Optional[str], str]:
    """根据音色名返回 (wav路径, 参考文本)。"""
    if not name:
        return None, ""
    wav_path = VOICES_DIR / f"{name}.wav"
    meta_path = VOICES_DIR / f"{name}.json"
    txt_path = VOICES_DIR / f"{name}.txt"

    ref_text = ""
    if meta_path.exists():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            ref_text = str(data.get("ref_text", ""))
        except Exception:
            ref_text = ""
    elif txt_path.exists():
        ref_text = txt_path.read_text(encoding="utf-8").strip()

    return (str(wav_path) if wav_path.exists() else None), ref_text


def save_voice_preset(name: str, audio_path: str, ref_text: str) -> str:
    """将参考音频与参考文本保存到 voices/ 目录。"""
    safe_name = "".join(ch for ch in (name or "").strip() if ch not in r'\/:*?"<>|').strip()
    if not safe_name:
        raise ValueError("请输入有效的音色名称。")
    if not audio_path or not Path(audio_path).exists():
        raise ValueError("请先上传或录制原始参考音频。")

    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    prepared = VoiceCloneEngine.preprocess_reference_audio(audio_path)
    target_wav = VOICES_DIR / f"{safe_name}.wav"
    shutil.copyfile(prepared, target_wav)
    if prepared != str(Path(audio_path)) and os.path.exists(prepared):
        os.remove(prepared)

    meta_path = VOICES_DIR / f"{safe_name}.json"
    meta_path.write_text(
        json.dumps(
            {
                "name": safe_name,
                "ref_text": (ref_text or "").strip(),
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(target_wav)
