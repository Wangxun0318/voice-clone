"""AI 观察者模式 · 流水线编排、预设管理、角色隔离与原子导出。"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from engine import OUTPUTS_DIR
from observer_dsp import (
    LoudnessReport,
    apply_gain_db,
    apply_mechanical_texture,
    apply_tempo_ffmpeg,
    check_dsp_capabilities,
    compress_pitch_contour,
    limit_and_export_master,
    load_mono_float,
    measure_audio_array,
    measure_audio_file,
    measure_slow_f0_std_semitones,
    sha256_array_pcm16,
    sha256_file,
    trim_edge_silence,
)

OBSERVER_OUTPUTS_DIR = OUTPUTS_DIR / "observer"
OBSERVER_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

EP001_SOURCE_DIR = Path("/Users/admin/MyCodex/单期/EP001-留一盏灯")

EP001_DEFAULT_SEGMENTS: List[Dict[str, object]] = [
    {"index": 1, "filename": "凌晨两点.wav", "role": "观察者", "pause_after": 0.25, "text": "凌晨两点，这栋楼里还有一盏灯亮着。厨房里没人。灯泡工作正常。"},
    {"index": 2, "filename": "四分钟后.wav", "role": "观察者", "pause_after": 0.35, "text": "四分钟后..."},
    {"index": 3, "filename": "儿子.wav", "role": "儿子", "pause_after": 0.42, "text": "（儿子对白）"},
    {"index": 4, "filename": "母亲.wav", "role": "母亲", "pause_after": 0.35, "text": "（母亲对白）"},
    {"index": 5, "filename": "根据厨房记录.wav", "role": "观察者", "pause_after": 0.55, "text": "根据厨房的记录，她这杯水，喝了三个小时。"},
    {"index": 6, "filename": "后来.wav", "role": "观察者", "pause_after": 0.25, "text": "后来..."},
    {"index": 7, "filename": "我把这条记录.wav", "role": "观察者", "pause_after": 0.65, "text": "我把这条记录..."},
    {"index": 8, "filename": "有人等你.wav", "role": "观察者", "pause_after": 1.00, "text": "有人等你..."},
    {"index": 9, "filename": "这里是.wav", "role": "观察者", "pause_after": 0.35, "text": "这里是..."},
    {"index": 10, "filename": "今天，系统.wav", "role": "观察者", "pause_after": 0.60, "text": "今天，系统..."},
    {"index": 11, "filename": "我起来喝水.wav", "role": "观察者", "pause_after": 0.00, "text": "我起来喝水。"},
]

# 需求 4.2 三套可比较预设
OBSERVER_PRESETS: Dict[str, Dict[str, object]] = {
    "AI 观察者（初始）": {
        "speed": 1.02,
        "default_pause": 0.25,
        "pitch_compress_pct": 15.0,
        "mechanical_pct": 10.0,
        "target_lufs": -16.0,
        "true_peak_dbtp": -1.5,
        "breath_mode": "关闭",
        "note": "全集主体，冷幽默照常陈述",
    },
    "系统记录": {
        "speed": 1.02,
        "default_pause": 0.20,
        "pitch_compress_pct": 25.0,
        "mechanical_pct": 18.0,
        "target_lufs": -16.0,
        "true_peak_dbtp": -1.5,
        "breath_mode": "关闭",
        "note": "更冷静的对照样本",
    },
    "微弱共情": {
        "speed": 0.98,
        "default_pause": 0.35,
        "pitch_compress_pct": 5.0,
        "mechanical_pct": 5.0,
        "target_lufs": -16.0,
        "true_peak_dbtp": -1.5,
        "breath_mode": "关闭",
        "note": "可选用于最后两句，声线保持不变",
    },
}

DEFAULT_OBSERVER_PRESET = "AI 观察者（初始）"

PERFORMANCE_TIPS = (
    "表演参考（仅显示，绝不拼入朗读文本）：用本人平时的音域，均匀地报告观察结果。"
    "读到「三个小时」不要笑或刻意加重。说「我起来喝水」时尾音稍收，像在重复刚学会的回答。"
)


@dataclass
class ObserverConfig:
    """AI 观察者模式渲染参数（严格分离：仅反映真实生效参数）。"""

    preset_name: str = DEFAULT_OBSERVER_PRESET
    render_mode: str = "observer"  # "raw" | "loudness_only" | "observer"
    speed: float = 1.02
    apply_speed_to_imported: bool = False  # 已有 WAV 默认不再二次变速
    default_pause: float = 0.25
    pitch_compress_pct: float = 15.0
    mechanical_pct: float = 10.0
    target_lufs: float = -16.0
    true_peak_dbtp: float = -1.5
    breath_mode: str = "关闭"
    # 高级采样参数（仅在克隆新旁白时生效，处理已有 WAV 时不调用 TTS）
    temperature: float = 0.55
    top_p: float = 0.85
    top_k: int = 30
    repetition_penalty: float = 1.08
    director_note: str = ""  # 仅作表演备注，绝不暗中覆盖手动值

    @classmethod
    def from_preset(cls, preset_name: str, **overrides) -> "ObserverConfig":
        base = dict(OBSERVER_PRESETS.get(preset_name, OBSERVER_PRESETS[DEFAULT_OBSERVER_PRESET]))
        base.pop("note", None)
        base["preset_name"] = preset_name if preset_name in OBSERVER_PRESETS else DEFAULT_OBSERVER_PRESET
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class SegmentItem:
    index: int
    source_path: str
    role: str = "观察者"  # "观察者" | "儿子" | "母亲" | "其他对白"
    pause_after: Optional[float] = None
    text: str = ""
    locked: bool = False
    version: int = 1
    is_imported_wav: bool = True
    # 可选逐句覆盖（优先级高于全局）
    pitch_compress_override: Optional[float] = None
    mechanical_override: Optional[float] = None
    speed_override: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def sanitize_project_name(name: str) -> str:
    """安全化项目名，禁止越出 outputs/observer 目录。"""
    raw = (name or "EP001").strip()
    raw = raw.replace("/", "_").replace("\\", "_").replace("..", "_")
    cleaned = re.sub(r'[<>:"|?*\x00-\x1f]', "_", raw).strip(" ._")
    return cleaned or "observer_project"


def generate_run_id() -> str:
    """含毫秒时间与随机后缀的运行 ID，防止同秒并发覆盖。"""
    now = datetime.now()
    ms = now.microsecond // 1000
    rand = secrets.token_hex(2)
    return f"{now.strftime('%Y%m%d_%H%M%S')}_{ms:03d}_{rand}"


def safe_run_dir(project_name: str, run_id: Optional[str] = None, base_dir: Path = OBSERVER_OUTPUTS_DIR) -> Path:
    safe_proj = sanitize_project_name(project_name)
    rid = run_id or generate_run_id()
    rid = re.sub(r"[^A-Za-z0-9_-]", "_", rid)
    base_resolved = base_dir.resolve()
    target = (base_resolved / safe_proj / rid).resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError(f"非法输出路径越界：{target}")
    target.mkdir(parents=True, exist_ok=True)
    return target


def build_ep001_segments(source_dir: Path = EP001_SOURCE_DIR) -> List[SegmentItem]:
    """按需求第 5 节严格顺序构建 EP001 只读素材列表（不导入 配音混音V1）。"""
    items: List[SegmentItem] = []
    for row in EP001_DEFAULT_SEGMENTS:
        wav_path = source_dir / str(row["filename"])
        is_dialogue = str(row["role"]) != "观察者"
        items.append(
            SegmentItem(
                index=int(row["index"]),
                source_path=str(wav_path),
                role=str(row["role"]),
                pause_after=float(row["pause_after"]),
                text=str(row["text"]),
                locked=is_dialogue,  # 母子对白默认锁定内容
                version=1,
                is_imported_wav=True,
            )
        )
    return items


def _atomic_write_json(path: Path, data: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="obs_manifest_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def render_observer_project(
    segments: Sequence[SegmentItem],
    config: ObserverConfig,
    project_name: str = "EP001-留一盏灯",
    output_base_dir: Path = OBSERVER_OUTPUTS_DIR,
    export_aac: bool = True,
    run_id: Optional[str] = None,
) -> Dict[str, object]:
    """执行完整 AI 观察者渲染流水线：
    1. 复制不可变 raw/ 副本（绝不修改源文件）
    2. 严格角色隔离处理（观察者 vs 儿子/母亲）
    3. 按角色感知响度匹配（短句不可靠时借用同角色邻段增益并标注）
    4. 保存独立编号分轨 tracks/，按实际样本数计算起止毫秒时间轴
    5. 无缝拼接（计入句首尾已有静音避免重复累加）+ 整轨 EBU R128 响度复测 + 真峰值限幅导出
    6. 原子写入 manifest.json
    """
    if not segments:
        raise ValueError("段落列表为空，请先导入 WAV 或加载 EP001 素材。")

    run_dir = safe_run_dir(project_name, run_id=run_id, base_dir=output_base_dir)
    raw_dir = run_dir / "raw"
    tracks_dir = run_dir / "tracks"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tracks_dir.mkdir(parents=True, exist_ok=True)

    caps = check_dsp_capabilities()
    processed_entries: List[Dict[str, object]] = []
    errors: List[Dict[str, object]] = []

    # 第一遍：加载干声、留存不可变 raw/ 副本、应用角色隔离 DSP 并测量响度
    work_sr: Optional[int] = None
    staged: List[Dict[str, object]] = []

    for seq_idx, seg in enumerate(segments, start=1):
        src = Path(seg.source_path)
        entry_meta: Dict[str, object] = {
            "order": seq_idx,
            "source_name": src.name,
            "source_path": str(src),
            "role": seg.role,
            "text": seg.text,
            "locked": seg.locked,
            "version": seg.version,
            "pause_after_target_sec": (
                0.0
                if seq_idx == len(segments) and seg.pause_after is None
                else (
                    float(seg.pause_after)
                    if seg.pause_after is not None
                    else float(config.default_pause)
                )
            ),
            "status": "ok",
            "error": None,
        }

        try:
            audio_raw, sr = load_mono_float(src)
            src_hash = sha256_file(src)
            raw_copy_name = f"{seq_idx:02d}_{seg.role}_{src.stem}.wav"
            raw_copy_path = raw_dir / raw_copy_name
            # 保留原采样率保存不可变干声副本
            sf.write(str(raw_copy_path), audio_raw.astype(np.float32), sr, subtype="PCM_24")

            if work_sr is None:
                work_sr = sr
            elif sr != work_sr:
                # 若多段原采样率不同，仅在内存重采样以供拼接（raw/ 保持原采样率）
                from scipy import signal as sp_signal

                g = np.gcd(sr, work_sr)
                audio_raw = sp_signal.resample_poly(audio_raw, work_sr // g, sr // g)
                sr = work_sr

            raw_rep = measure_audio_array(audio_raw, sr)
            entry_meta["source_sha256"] = src_hash
            entry_meta["raw_copy"] = str(raw_copy_path)
            entry_meta["raw_sample_rate"] = sr
            entry_meta["raw_loudness"] = raw_rep.to_dict()

            # 1) 仅清理句首尾多余空白（保留起音、气口和尾韵）
            if config.render_mode == "raw":
                proc = audio_raw.copy()
                kept_head, kept_tail = 0.0, 0.0
            else:
                proc, kept_head, kept_tail = trim_edge_silence(audio_raw, sr)

            is_observer = seg.role == "观察者"
            applied_pitch = 0.0
            applied_mech = 0.0
            applied_speed = 1.0
            f0_before = None
            f0_after = None

            # 2) 严格角色隔离：仅观察者角色在 observer 模式下经过音高起伏收敛、机械感与语速
            if config.render_mode == "observer" and is_observer:
                eff_pitch = (
                    seg.pitch_compress_override
                    if seg.pitch_compress_override is not None
                    else config.pitch_compress_pct
                )
                eff_mech = (
                    seg.mechanical_override
                    if seg.mechanical_override is not None
                    else config.mechanical_pct
                )
                # 首次导入已有 WAV 默认不再次应用生成语速（除非逐句显式覆盖或用户开启）
                if seg.speed_override is not None:
                    eff_speed = float(seg.speed_override)
                elif seg.is_imported_wav and not config.apply_speed_to_imported:
                    eff_speed = 1.0
                else:
                    eff_speed = float(config.speed)

                if eff_pitch > 0.0:
                    std_b, base_b = measure_slow_f0_std_semitones(proc, sr)
                    proc = compress_pitch_contour(proc, sr, eff_pitch)
                    std_a, base_a = measure_slow_f0_std_semitones(proc, sr)
                    f0_before = {"slow_std_semitones": round(std_b, 3), "base_hz": round(base_b, 1)}
                    f0_after = {"slow_std_semitones": round(std_a, 3), "base_hz": round(base_a, 1)}
                    applied_pitch = float(eff_pitch)

                if abs(eff_speed - 1.0) >= 1e-3:
                    proc = apply_tempo_ffmpeg(proc, sr, eff_speed)
                    applied_speed = float(eff_speed)

                if eff_mech > 0.0:
                    proc = apply_mechanical_texture(proc, sr, eff_mech)
                    applied_mech = float(eff_mech)

            post_dsp_rep = measure_audio_array(proc, sr)

            entry_meta["kept_head_sec"] = round(kept_head, 3)
            entry_meta["kept_tail_sec"] = round(kept_tail, 3)
            entry_meta["applied_dsp"] = {
                "role_isolated_bypass": not (config.render_mode == "observer" and is_observer),
                "pitch_compress_pct": applied_pitch,
                "mechanical_pct": applied_mech,
                "speed": applied_speed,
                "breath_mode": "关闭",
                "f0_before": f0_before,
                "f0_after": f0_after,
            }
            entry_meta["pre_level_loudness"] = post_dsp_rep.to_dict()

            staged.append(
                {
                    "meta": entry_meta,
                    "audio": proc,
                    "sr": sr,
                    "rep": post_dsp_rep,
                }
            )
        except Exception as exc:
            entry_meta["status"] = "failed"
            entry_meta["error"] = str(exc)
            errors.append({"order": seq_idx, "source_name": src.name, "error": str(exc)})
            processed_entries.append(entry_meta)

    if not staged or work_sr is None:
        manifest = {
            "project_name": project_name,
            "run_id": run_dir.name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "complete": False,
            "config": config.to_dict(),
            "capabilities": caps,
            "segments": processed_entries,
            "errors": errors,
        }
        _atomic_write_json(run_dir / "manifest.json", manifest)
        raise RuntimeError(f"没有可处理的有效音频段（共 {len(errors)} 段失败）。")

    # 第二遍：按角色计算响度匹配增益（短句测量不可靠时借用同角色邻段增益并标注）
    role_reliable_gains: Dict[str, List[float]] = {}
    for item in staged:
        rep: LoudnessReport = item["rep"]
        role = str(item["meta"]["role"])
        if rep.reliable and rep.integrated_lufs is not None:
            g_db = float(config.target_lufs) - float(rep.integrated_lufs)
            role_reliable_gains.setdefault(role, []).append(max(-20.0, min(26.0, g_db)))

    mix_chunks: List[np.ndarray] = []
    cursor_samples = 0

    for idx_in_staged, item in enumerate(staged):
        meta = item["meta"]
        audio: np.ndarray = item["audio"]
        sr = int(item["sr"])
        rep: LoudnessReport = item["rep"]
        role = str(meta["role"])

        if config.render_mode == "raw":
            gain_db = 0.0
            gain_note = "原始电平（未做响度匹配）"
        elif rep.reliable and rep.integrated_lufs is not None:
            gain_db = max(-20.0, min(26.0, float(config.target_lufs) - float(rep.integrated_lufs)))
            gain_note = "独立 EBU R128 测量匹配"
        else:
            peer_gains = role_reliable_gains.get(role)
            if peer_gains:
                gain_db = float(np.median(peer_gains))
                gain_note = f"短句测量不可靠，借用同角色({role})邻段中位增益"
            elif rep.integrated_lufs is not None and rep.integrated_lufs > -60.0:
                gain_db = max(-20.0, min(26.0, float(config.target_lufs) - float(rep.integrated_lufs)))
                gain_note = "短句使用 K-weighted 估算增益"
            else:
                gain_db = 0.0
                gain_note = "电平过低，跳过增益防止放大噪声"

        leveled = apply_gain_db(audio, gain_db)
        # 单轨防削波安全软护栏（保证独立分轨本身无硬削波）
        peak = float(np.max(np.abs(leveled)))
        ceiling_lin = 10.0 ** (float(config.true_peak_dbtp) / 20.0)
        if peak > ceiling_lin:
            leveled = leveled * (ceiling_lin / peak)

        # 保存独立编号分轨 tracks/
        track_name = f"{meta['order']:02d}_{role}_{Path(meta['source_name']).stem}.wav"
        track_path = tracks_dir / track_name
        sf.write(str(track_path), leveled.astype(np.float32), sr, subtype="PCM_24")

        track_rep = measure_audio_array(leveled, sr)
        start_ms = round(cursor_samples * 1000.0 / sr, 1)
        end_ms = round((cursor_samples + len(leveled)) * 1000.0 / sr, 1)

        meta["applied_gain_db"] = round(gain_db, 2)
        meta["gain_note"] = gain_note
        meta["track_path"] = str(track_path)
        meta["track_pcm16_sha256"] = sha256_array_pcm16(leveled)
        meta["track_loudness"] = track_rep.to_dict()
        meta["start_ms"] = start_ms
        meta["end_ms"] = end_ms
        meta["duration_sec"] = round(len(leveled) / float(sr), 3)

        mix_chunks.append(leveled)
        cursor_samples += len(leveled)

        # 计算句间补充静音：计入本段尾部与下段首部已保留静音，避免重复累加
        if idx_in_staged < len(staged) - 1:
            target_pause = float(meta["pause_after_target_sec"])
            next_head = float(staged[idx_in_staged + 1]["meta"].get("kept_head_sec", 0.0))
            this_tail = float(meta.get("kept_tail_sec", 0.0))
            extra_pause = max(0.0, target_pause - this_tail - next_head)
            meta["inserted_silence_sec"] = round(extra_pause, 3)
            if extra_pause > 0.0:
                sil_samples = int(round(extra_pause * sr))
                if sil_samples > 0:
                    mix_chunks.append(np.zeros(sil_samples, dtype=np.float64))
                    cursor_samples += sil_samples
        else:
            meta["inserted_silence_sec"] = 0.0

        processed_entries.append(meta)

    # 按 order 排序清单
    processed_entries.sort(key=lambda m: int(m["order"]))

    full_mix = np.concatenate(mix_chunks, axis=0)
    mix_wav_path = run_dir / "mix.wav"
    preview_m4a_path = run_dir / "preview.m4a" if export_aac else None

    if config.render_mode == "raw":
        # raw 模式不做响度归一化，仅导出 48kHz 24-bit 对照
        sf.write(str(mix_wav_path), full_mix.astype(np.float32), work_sr, subtype="PCM_24")
        wav_rep = measure_audio_file(mix_wav_path)
        master_info = {
            "wav_path": str(mix_wav_path),
            "m4a_path": None,
            "wav_report": wav_rep.to_dict(),
            "aac_report": None,
            "initial_gain_db": 0.0,
        }
    else:
        master_info = limit_and_export_master(
            full_mix,
            work_sr,
            wav_out=mix_wav_path,
            m4a_out=preview_m4a_path,
            target_lufs=float(config.target_lufs),
            true_peak_ceiling_dbtp=float(config.true_peak_dbtp),
            export_sr=48000,
        )

    is_complete = len(errors) == 0 and len(staged) == len(segments)
    manifest = {
        "project_name": project_name,
        "run_id": run_dir.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "complete": is_complete,
        "segment_count": len(segments),
        "succeeded_count": len(staged),
        "failed_count": len(errors),
        "config": config.to_dict(),
        "capabilities": caps,
        "master": master_info,
        "segments": processed_entries,
        "errors": errors,
    }
    manifest_path = run_dir / "manifest.json"
    _atomic_write_json(manifest_path, manifest)

    return {
        "run_dir": str(run_dir),
        "manifest_path": str(manifest_path),
        "mix_wav": str(mix_wav_path),
        "preview_m4a": str(preview_m4a_path) if preview_m4a_path and preview_m4a_path.exists() else None,
        "complete": is_complete,
        "master": master_info,
        "segments": processed_entries,
        "errors": errors,
    }


def render_ab_comparison_bundle(
    segments: Sequence[SegmentItem],
    observer_config: ObserverConfig,
    project_name: str = "EP001-留一盏灯",
    output_base_dir: Path = OBSERVER_OUTPUTS_DIR,
    export_aac: bool = True,
) -> Dict[str, Dict[str, object]]:
    """对同一组干声依次渲染：原始 / 仅调响 / 观察者，用于等响度 A/B 对比（不调用 TTS）。"""
    cfg_raw = ObserverConfig(
        preset_name="原始电平",
        render_mode="raw",
        default_pause=observer_config.default_pause,
        target_lufs=observer_config.target_lufs,
        true_peak_dbtp=observer_config.true_peak_dbtp,
    )
    cfg_loud = ObserverConfig(
        preset_name="仅调响",
        render_mode="loudness_only",
        default_pause=observer_config.default_pause,
        pitch_compress_pct=0.0,
        mechanical_pct=0.0,
        target_lufs=observer_config.target_lufs,
        true_peak_dbtp=observer_config.true_peak_dbtp,
    )
    cfg_obs = ObserverConfig(**observer_config.to_dict())
    cfg_obs.render_mode = "observer"

    res_raw = render_observer_project(
        segments, cfg_raw, project_name=f"{project_name}_raw", output_base_dir=output_base_dir, export_aac=False
    )
    res_loud = render_observer_project(
        segments, cfg_loud, project_name=f"{project_name}_loudness_only", output_base_dir=output_base_dir, export_aac=export_aac
    )
    res_obs = render_observer_project(
        segments, cfg_obs, project_name=f"{project_name}_observer", output_base_dir=output_base_dir, export_aac=export_aac
    )
    return {
        "raw": res_raw,
        "loudness_only": res_loud,
        "observer": res_obs,
    }
