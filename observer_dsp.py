"""AI 观察者模式 · 真实本地浮点音频 DSP 与 EBU R128 响度引擎。

所有音频处理均在 float64/float32 浮点域完成，零外部联网依赖：
- 仅依赖本机已安装的 numpy / scipy / soundfile / ffmpeg
- 音高起伏收敛：YIN F0 估计 + 慢速句调包络分离 + 有声段 TD-PSOLA（保留普通话声调与基准音高）
- 机械感：零相位并行频带塑形 + 轻微平稳微调与动态微控（无回声、无金属颤音、无单声道抵消）
- 响度与真峰值：FFmpeg ebur128 真测量 + 两阶段限幅 + WAV/AAC 解码后复测
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy import signal


def find_ffmpeg() -> Optional[str]:
    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    return ffmpeg_bin if Path(ffmpeg_bin).exists() else None


def check_dsp_capabilities() -> Dict[str, object]:
    """检测本机 FFmpeg 与音频处理依赖可用性。"""
    ffmpeg_bin = find_ffmpeg()
    has_ebur128 = False
    has_alimiter = False
    has_atempo = False
    if ffmpeg_bin:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-filters"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            txt = proc.stdout + proc.stderr
            has_ebur128 = "ebur128" in txt
            has_alimiter = "alimiter" in txt
            has_atempo = "atempo" in txt
        except Exception:
            pass

    return {
        "ffmpeg": bool(ffmpeg_bin),
        "ffmpeg_path": ffmpeg_bin,
        "ebur128": has_ebur128,
        "alimiter": has_alimiter,
        "atempo": has_atempo,
        "pitch_contour": True,  # 纯 numpy+scipy YIN + TD-PSOLA
        "mechanical_fx": True,  # 纯 numpy+scipy 零相位并行滤波与微调制
        "breath_attenuation": False,  # 里程碑二待验证：暂标记禁用，避免误伤清辅音
    }


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array_pcm16(audio: np.ndarray) -> str:
    clipped = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def load_mono_float(path: str | Path) -> Tuple[np.ndarray, int]:
    """只读加载音频为单声道 float64 [-1, 1] 与原采样率，拒绝空文件或非有限样本。"""
    p = Path(path)
    if not p.exists() or not p.is_file() or p.stat().st_size == 0:
        raise ValueError(f"音频文件不存在或为空：{p}")
    try:
        data, sr = sf.read(str(p), dtype="float64", always_2d=True)
    except Exception as exc:
        raise ValueError(f"音频文件损坏或无法解码：{p.name} ({exc})") from exc

    if data.size == 0 or sr <= 0:
        raise ValueError(f"音频文件无有效样本：{p.name}")
    mono = np.mean(data, axis=1)
    if not np.all(np.isfinite(mono)):
        raise ValueError(f"音频包含 NaN/Inf 非有限样本：{p.name}")
    if float(np.max(np.abs(mono))) < 1e-7:
        raise ValueError(f"音频为纯静音，跳过以防放大底噪：{p.name}")
    return mono, int(sr)


@dataclass
class LoudnessReport:
    integrated_lufs: Optional[float]
    true_peak_dbtp: Optional[float]
    sample_peak_dbfs: float
    rms_dbfs: float
    duration_sec: float
    reliable: bool
    note: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _k_weighted_rms_lufs(audio: np.ndarray, sr: int) -> float:
    """近似 ITU-R BS.1770 K-weighting 响度估算（短句或无 ebur128 时辅助使用）。"""
    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0:
        return -70.0
    # 简易高通 + 高频架式近似 K-weighting
    try:
        sos_hp = signal.butter(2, 60.0 / (0.5 * sr), btype="highpass", output="sos")
        y = signal.sosfilt(sos_hp, x)
    except Exception:
        y = x
    mean_sq = float(np.mean(y * y))
    if mean_sq <= 1e-14:
        return -70.0
    return float(-0.691 + 10.0 * math.log10(mean_sq))


def measure_audio_file(path: str | Path) -> LoudnessReport:
    """使用 FFmpeg ebur128 测量文件真实综合响度（LUFS）与真峰值（dBTP）。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"待测量音频不存在：{p}")

    # 解码样本计算时长/RMS/sample peak（兼容 m4a/aac via ffmpeg fallback）
    try:
        audio, sr = load_mono_float(p)
        duration = len(audio) / float(sr)
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio * audio)))
        sample_peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
        rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
        kw_est = _k_weighted_rms_lufs(audio, sr)
    except Exception:
        duration = 0.0
        sample_peak_dbfs = -120.0
        rms_dbfs = -120.0
        kw_est = -70.0

    ffmpeg_bin = find_ffmpeg()
    integrated: Optional[float] = None
    true_peak: Optional[float] = None
    reliable = False
    note = ""

    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-nostats",
            "-i",
            str(p),
            "-filter_complex",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        stderr = proc.stderr or ""
        # 解析 Summary 段
        summary_idx = stderr.rfind("Summary:")
        summary_block = stderr[summary_idx:] if summary_idx != -1 else stderr

        m_i = re.search(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", summary_block)
        m_tp = re.search(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", summary_block)
        if m_i:
            val_i = float(m_i.group(1))
            if val_i > -69.5:
                integrated = val_i
                reliable = True
            else:
                note = "ebur128 门控未命中（片段过短或电平极低）"
        if m_tp:
            true_peak = float(m_tp.group(1))
        if duration == 0.0:
            m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
            if m_dur:
                duration = (
                    int(m_dur.group(1)) * 3600
                    + int(m_dur.group(2)) * 60
                    + float(m_dur.group(3))
                )
    else:
        note = "FFmpeg 不可用，使用 K-weighted 估算"

    if integrated is None:
        integrated = kw_est
        reliable = False
        if not note:
            note = "使用 K-weighted 估算"

    if true_peak is None:
        true_peak = sample_peak_dbfs

    # 短于 1.2 秒的短句标记 ebur128 可靠性提示
    if duration > 0 and duration < 1.2:
        reliable = False
        note = (note + "；" if note else "") + f"短句({duration:.2f}s)建议参考同角色邻段增益"

    return LoudnessReport(
        integrated_lufs=round(integrated, 2),
        true_peak_dbtp=round(true_peak, 2),
        sample_peak_dbfs=round(sample_peak_dbfs, 2),
        rms_dbfs=round(rms_dbfs, 2),
        duration_sec=round(duration, 3),
        reliable=reliable,
        note=note,
    )


def measure_audio_array(audio: np.ndarray, sr: int) -> LoudnessReport:
    """将内存浮点音频写入临时 wav 后用 FFmpeg ebur128 测量。"""
    fd, tmp_wav = tempfile.mkstemp(prefix="obs_meas_", suffix=".wav")
    os.close(fd)
    try:
        sf.write(tmp_wav, np.asarray(audio, dtype=np.float32), sr, subtype="FLOAT")
        return measure_audio_file(tmp_wav)
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def trim_edge_silence(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -46.0,
    keep_head_ms: float = 45.0,
    keep_tail_ms: float = 85.0,
) -> Tuple[np.ndarray, float, float]:
    """仅清理句首尾多余空白，保留起音、气口和尾韵。

    返回 (裁剪后音频, 保留的首部静音秒数, 保留的尾部静音秒数)。
    """
    x = np.asarray(audio, dtype=np.float64)
    n = len(x)
    if n == 0:
        return x, 0.0, 0.0

    frame_len = max(1, int(sr * 0.01))  # 10ms
    hop = frame_len
    n_frames = max(1, n // hop)
    frames = x[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-14)
    peak_rms = float(np.max(rms))
    abs_thresh = 10.0 ** (threshold_db / 20.0)
    # 相对峰值 -36 dB 与绝对阈值取较高者，防止把底噪当人声，同时不切弱起音
    eff_thresh = max(abs_thresh, peak_rms * (10.0 ** (-36.0 / 20.0)))

    active = np.where(rms >= eff_thresh)[0]
    if active.size == 0:
        return x, 0.0, 0.0

    first_active_sample = int(active[0] * hop)
    last_active_sample = min(n, int((active[-1] + 1) * hop))

    keep_head_samples = int(sr * keep_head_ms / 1000.0)
    keep_tail_samples = int(sr * keep_tail_ms / 1000.0)

    start = max(0, first_active_sample - keep_head_samples)
    end = min(n, last_active_sample + keep_tail_samples)

    trimmed = x[start:end].copy()
    # 边缘 5ms 微淡入淡出防止切点咔哒声
    fade = min(int(sr * 0.005), len(trimmed) // 4)
    if fade > 1:
        trimmed[:fade] *= np.linspace(0.0, 1.0, fade)
        trimmed[-fade:] *= np.linspace(1.0, 0.0, fade)

    kept_head_sec = (first_active_sample - start) / float(sr)
    kept_tail_sec = (end - last_active_sample) / float(sr)
    return trimmed, max(0.0, kept_head_sec), max(0.0, kept_tail_sec)


def estimate_f0_yin(
    audio: np.ndarray,
    sr: int,
    frame_sec: float = 0.04,
    hop_sec: float = 0.01,
    fmin: float = 75.0,
    fmax: float = 380.0,
    threshold: float = 0.18,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """向量化 YIN 基频估计，返回 (f0_hz, voiced_mask, hop_samples)。"""
    x = np.asarray(audio, dtype=np.float64)
    win = int(round(sr * frame_sec))
    hop = max(1, int(round(sr * hop_sec)))
    tau_min = max(2, int(sr / fmax))
    tau_max = min(win // 2, int(sr / fmin))
    if len(x) < win or tau_max <= tau_min + 2:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=bool), hop

    n_frames = 1 + (len(x) - win) // hop
    f0 = np.zeros(n_frames, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)

    # 能量门限：排除静音与极弱呼吸帧
    global_rms = float(np.sqrt(np.mean(x * x) + 1e-14))
    energy_gate = max(1e-4, global_rms * 0.12)

    # 预计算 FFT 大小加速自相关
    n_fft = 1 << (win * 2 - 1).bit_length()
    taus = np.arange(1, tau_max + 1, dtype=np.float64)

    for i in range(n_frames):
        seg = x[i * hop : i * hop + win]
        seg = seg - np.mean(seg)
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-14))
        if rms < energy_gate:
            continue

        # 差函数 d(tau) 通过 FFT 快速计算（仅在前一半窗口累积）
        w_half = win - tau_max
        if w_half <= 16:
            continue
        a = seg[:w_half]
        energy_a = float(np.sum(a * a))
        # 滑动能量 sum_{j=0}^{w_half-1} seg[j+tau]^2
        sq_prefix = np.concatenate(([0.0], np.cumsum(seg * seg)))
        energy_b = sq_prefix[w_half : w_half + tau_max + 1] - sq_prefix[: tau_max + 1]

        # 互相关 sum_{j=0}^{w_half-1} seg[j] * seg[j+tau]
        fa = np.fft.rfft(a, n=n_fft)
        fb = np.fft.rfft(seg, n=n_fft)
        corr = np.fft.irfft(np.conj(fa) * fb, n=n_fft)[: tau_max + 1]

        d = energy_a + energy_b - 2.0 * corr
        d[0] = 0.0
        d = np.maximum(d, 0.0)

        # 累积均值归一化差函数 CMNDF
        cmndf = np.ones(tau_max + 1, dtype=np.float64)
        cumsum_d = np.cumsum(d[1:])
        valid = cumsum_d > 1e-12
        cmndf[1:][valid] = d[1:][valid] * taus[valid] / cumsum_d[valid]

        # 在 [tau_min, tau_max] 找第一个低于阈值的局部极小值
        sub = cmndf[tau_min : tau_max + 1]
        below = np.where(sub < threshold)[0]
        if below.size == 0:
            continue
        idx = int(below[0]) + tau_min
        while idx + 1 <= tau_max and cmndf[idx + 1] < cmndf[idx]:
            idx += 1

        # 抛物线插值细化 tau
        best_tau = float(idx)
        if tau_min < idx < tau_max:
            s0, s1, s2 = cmndf[idx - 1], cmndf[idx], cmndf[idx + 1]
            denom = 2.0 * (s0 - 2.0 * s1 + s2)
            if abs(denom) > 1e-12:
                delta = (s0 - s2) / denom
                if abs(delta) < 1.0:
                    best_tau = idx + delta

        freq = sr / best_tau
        if fmin <= freq <= fmax:
            f0[i] = freq
            voiced[i] = True

    # 3 帧中值滤波去除偶发倍频/半频毛刺
    if np.sum(voiced) >= 5:
        v_idx = np.where(voiced)[0]
        f0_v = f0[v_idx]
        med = signal.medfilt(f0_v, kernel_size=3)
        # 剔除偏离中值超过 0.7 个八度的异常跳点
        ratio = np.maximum(f0_v / np.maximum(med, 1.0), med / np.maximum(f0_v, 1.0))
        bad = ratio > 1.6
        voiced[v_idx[bad]] = False
        f0[v_idx[bad]] = 0.0

    return f0, voiced, hop


def measure_slow_f0_std_semitones(audio: np.ndarray, sr: int) -> Tuple[float, float]:
    """测量慢速句调音高起伏标准差（半音）与基准音高（Hz），用于客观验证起伏收敛真实生效。"""
    f0, voiced, hop = estimate_f0_yin(audio, sr)
    if np.sum(voiced) < 8:
        return 0.0, 0.0
    v_idx = np.where(voiced)[0]
    base_hz = float(np.median(f0[v_idx]))
    semi = np.zeros_like(f0)
    semi[v_idx] = 12.0 * np.log2(f0[v_idx] / base_hz)

    # 线性插值到连续轨迹后提取慢速包络（约 1.8 Hz 低通）
    all_idx = np.arange(len(f0))
    interp_semi = np.interp(all_idx, v_idx, semi[v_idx])
    frame_rate = sr / float(hop)
    cutoff = min(1.8, 0.4 * frame_rate)
    if len(interp_semi) > 15 and cutoff > 0.1:
        sos = signal.butter(2, cutoff / (0.5 * frame_rate), btype="lowpass", output="sos")
        slow = signal.sosfiltfilt(sos, interp_semi)
    else:
        slow = interp_semi
    return float(np.std(slow[v_idx])), base_hz


def compress_pitch_contour(
    audio: np.ndarray,
    sr: int,
    amount_pct: float,
) -> np.ndarray:
    """音高起伏收敛（0%–40%）：仅压缩慢速句调起伏，保留本人基准音高与普通话音节内声调。

    amount_pct == 0 时 100% 旁路返回原音频副本。
    """
    x = np.asarray(audio, dtype=np.float64)
    amt = max(0.0, min(40.0, float(amount_pct))) / 100.0
    if amt <= 1e-6 or len(x) < int(sr * 0.12):
        return x.copy()

    f0, voiced, hop = estimate_f0_yin(x, sr)
    v_idx = np.where(voiced)[0]
    if v_idx.size < 8:
        return x.copy()

    # 1. 计算本人基准音高（中位数，不整体降调）
    base_hz = float(np.median(f0[v_idx]))
    semi = np.zeros_like(f0)
    semi[v_idx] = 12.0 * np.log2(f0[v_idx] / base_hz)

    # 2. 分离慢速句调（<1.8 Hz）与音节内普通话声调（>=1.8 Hz）
    all_idx = np.arange(len(f0))
    interp_semi = np.interp(all_idx, v_idx, semi[v_idx])
    frame_rate = sr / float(hop)
    cutoff = min(1.8, 0.4 * frame_rate)
    if len(interp_semi) > 15 and cutoff > 0.1:
        sos = signal.butter(2, cutoff / (0.5 * frame_rate), btype="lowpass", output="sos")
        slow_contour = signal.sosfiltfilt(sos, interp_semi)
    else:
        slow_contour = interp_semi

    # 仅压缩慢速句调分量，快速声调分量 (semi - slow_contour) 完整保留
    target_ratio_frames = np.ones(len(f0), dtype=np.float64)
    shift_semi = -amt * slow_contour
    # 限制单帧最大微调幅度在 ±3.5 半音内，防止极端音质失真
    shift_semi = np.clip(shift_semi, -3.5, 3.5)
    target_ratio_frames[v_idx] = np.power(2.0, shift_semi[v_idx] / 12.0)

    # 3. 逐有声连续段执行 TD-PSOLA 基音周期重排（无声段/清辅音完全直通）
    y = x.copy()
    # 找出连续有声区间
    padded = np.concatenate(([False], voiced, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]

    for s_f, e_f in zip(starts, ends):
        if e_f - s_f < 3:
            continue
        seg_start = max(0, int(s_f * hop))
        seg_end = min(len(x), int(e_f * hop + hop))
        seg_len = seg_end - seg_start
        if seg_len < int(sr * 0.04):
            continue

        # 估计该连续有声段的基音标记（pitch marks）
        marks = []
        pos = seg_start
        while pos < seg_end:
            f_idx = min(len(f0) - 1, max(s_f, pos // hop))
            hz = f0[f_idx] if f0[f_idx] > 0 else base_hz
            period = max(int(sr / 380.0), min(int(sr / 75.0), int(round(sr / hz))))
            # 在局部寻找峰值对齐，减少相位涂抹
            lo = max(seg_start, pos - period // 4)
            hi = min(seg_end, pos + period // 4 + 1)
            if hi > lo:
                peak_rel = int(np.argmax(x[lo:hi]))
                mark = lo + peak_rel
            else:
                mark = pos
            if not marks or mark > marks[-1] + period // 2:
                marks.append(mark)
            pos = mark + period

        if len(marks) < 3:
            continue

        marks_arr = np.array(marks, dtype=np.float64)
        out_seg = np.zeros(seg_len, dtype=np.float64)
        win_sum = np.zeros(seg_len, dtype=np.float64)

        # 按目标 F0 比例生成合成基音标记，保持总时长严格不变
        syn_pos = float(seg_start)
        while syn_pos < seg_end:
            f_idx = min(len(f0) - 1, max(s_f, int(syn_pos) // hop))
            hz = f0[f_idx] if f0[f_idx] > 0 else base_hz
            ratio = float(target_ratio_frames[f_idx])
            src_period = sr / max(hz, 60.0)
            syn_period = src_period / max(ratio, 0.5)

            # 找最近的原始基音标记
            nearest_idx = int(np.argmin(np.abs(marks_arr - syn_pos)))
            m_pos = int(marks_arr[nearest_idx])
            half_w = max(16, int(round(src_period)))
            w_len = 2 * half_w + 1
            hann = np.hanning(w_len)

            # 从原音频截取基音谷-峰-谷单周期双倍 Hann 窗
            src_lo = m_pos - half_w
            src_hi = m_pos + half_w + 1
            grain = np.zeros(w_len, dtype=np.float64)
            valid_lo = max(0, src_lo)
            valid_hi = min(len(x), src_hi)
            if valid_hi > valid_lo:
                grain[valid_lo - src_lo : valid_hi - src_lo] = x[valid_lo:valid_hi]
            grain *= hann

            # 叠加到输出段
            dst_center = int(round(syn_pos)) - seg_start
            dst_lo = dst_center - half_w
            dst_hi = dst_center + half_w + 1
            o_lo = max(0, dst_lo)
            o_hi = min(seg_len, dst_hi)
            if o_hi > o_lo:
                g_lo = o_lo - dst_lo
                g_hi = o_hi - dst_lo
                out_seg[o_lo:o_hi] += grain[g_lo:g_hi]
                win_sum[o_lo:o_hi] += hann[g_lo:g_hi]

            syn_pos += max(12.0, syn_period)

        # 归一化重叠权重并与边界 12ms 交叉淡化，保证无缝无爆音
        nonzero = win_sum > 1e-4
        proc_seg = x[seg_start:seg_end].copy()
        proc_seg[nonzero] = out_seg[nonzero] / win_sum[nonzero]

        fade = min(int(sr * 0.012), seg_len // 4)
        blend = np.ones(seg_len, dtype=np.float64)
        if fade > 1:
            blend[:fade] = np.linspace(0.0, 1.0, fade)
            blend[-fade:] = np.linspace(1.0, 0.0, fade)
        y[seg_start:seg_end] = x[seg_start:seg_end] * (1.0 - blend) + proc_seg * blend

    return y


def apply_mechanical_texture(
    audio: np.ndarray,
    sr: int,
    mechanical_pct: float,
) -> np.ndarray:
    """机械感（0%–100%，0 完全旁路）：零相位并行滤波 + 轻微平稳微调与动态微控。

    - 使用 sosfiltfilt（零相位），严格无延迟、无单声道相位抵消
    - 避免持续回声、金属颤音和明显变调
    """
    x = np.asarray(audio, dtype=np.float64)
    pct = max(0.0, min(100.0, float(mechanical_pct)))
    if pct <= 1e-6 or len(x) < 64:
        return x.copy()

    # 温和的干湿混合映射：10% 细腻可辨，30% 明显电子记录感，100% 强电子质感但仍保持清晰可懂
    wet_mix = (pct / 100.0) * 0.65
    nyq = 0.5 * sr

    # 1. 零相位频带塑形：略收低频闷重（<140Hz），提亮中高频记录仪质感（900–3800 Hz）
    sos_hp = signal.butter(2, min(140.0 / nyq, 0.45), btype="highpass", output="sos")
    sos_bp = signal.butter(
        2,
        [min(900.0 / nyq, 0.35), min(3800.0 / nyq, 0.85)],
        btype="bandpass",
        output="sos",
    )
    cleaned = signal.sosfiltfilt(sos_hp, x)
    presence = signal.sosfiltfilt(sos_bp, cleaned)

    # 2. 极轻微平稳载波微调制（仅作用于中高频存在感支路，无颤音/回声）
    t = np.arange(len(x), dtype=np.float64) / float(sr)
    mod_depth = 0.08 + 0.18 * (pct / 100.0)
    carrier = 1.0 + mod_depth * np.sin(2.0 * np.pi * 62.0 * t)
    textured_presence = presence * carrier

    # 3. 平稳短时动态微压缩（收紧语流音量起伏，更像冷静的 AI 观察者）
    env_win = max(1, int(sr * 0.025))
    kernel = np.ones(env_win, dtype=np.float64) / float(env_win)
    env = np.sqrt(np.convolve(cleaned * cleaned, kernel, mode="same") + 1e-10)
    target_env = np.power(env, 0.68) * (np.mean(env) ** 0.32 + 1e-8)
    gain_smooth = np.clip(target_env / (env + 1e-8), 0.55, 1.65)
    leveled = cleaned * gain_smooth

    # 4. 零相位并行合成 + 极轻软饱和
    wet = leveled + 0.72 * textured_presence
    drive = 1.0 + 0.55 * (pct / 100.0)
    wet = np.tanh(wet * drive) / math.tanh(drive)

    # RMS 能量对齐，避免切换机械感引起感知音量跳变
    rms_dry = float(np.sqrt(np.mean(x * x) + 1e-12))
    rms_wet = float(np.sqrt(np.mean(wet * wet) + 1e-12))
    if rms_wet > 1e-9:
        wet = wet * (rms_dry / rms_wet)

    out = x * (1.0 - wet_mix) + wet * wet_mix
    # 最终 RMS 再次贴合干声
    rms_out = float(np.sqrt(np.mean(out * out) + 1e-12))
    if rms_out > 1e-9:
        out = out * (rms_dry / rms_out)
    return out


def apply_tempo_ffmpeg(audio: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """保持音高的无变调语速调节（speed==1.0 时完全旁路）。"""
    x = np.asarray(audio, dtype=np.float64)
    spd = float(speed)
    if abs(spd - 1.0) < 1e-3:
        return x.copy()
    spd = max(0.85, min(1.15, spd))
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        return x.copy()

    fd_in, tmp_in = tempfile.mkstemp(prefix="obs_spd_in_", suffix=".wav")
    fd_out, tmp_out = tempfile.mkstemp(prefix="obs_spd_out_", suffix=".wav")
    os.close(fd_in)
    os.close(fd_out)
    try:
        sf.write(tmp_in, x.astype(np.float32), sr, subtype="FLOAT")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            tmp_in,
            "-filter:a",
            f"atempo={spd:.4f}",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-c:a",
            "pcm_f32le",
            tmp_out,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return x.copy()
        y, _ = load_mono_float(tmp_out)
        return y
    finally:
        for f in (tmp_in, tmp_out):
            if os.path.exists(f):
                os.remove(f)


def apply_gain_db(audio: np.ndarray, gain_db: float) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if abs(gain_db) < 1e-4:
        return x.copy()
    return x * (10.0 ** (float(gain_db) / 20.0))


def limit_and_export_master(
    audio: np.ndarray,
    sr: int,
    wav_out: str | Path,
    m4a_out: Optional[str | Path] = None,
    target_lufs: float = -16.0,
    true_peak_ceiling_dbtp: float = -1.5,
    export_sr: int = 48000,
) -> Dict[str, object]:
    """整轨响度复测、真峰值限制、48 kHz 24-bit 单声道 WAV 与 AAC 导出及解码复测。

    采用临时文件校验通过后再原子替换目标文件，避免并发或中断损坏成品。
    """
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("未检测到本机 FFmpeg，无法完成 EBU R128 响度复测与真峰值限幅导出。")

    wav_target = Path(wav_out)
    wav_target.parent.mkdir(parents=True, exist_ok=True)
    m4a_target = Path(m4a_out) if m4a_out else None
    if m4a_target:
        m4a_target.parent.mkdir(parents=True, exist_ok=True)

    # 第一步：先在内存测量当前整轨响度并做线性增益对齐
    pre_rep = measure_audio_array(audio, sr)
    gain_db = 0.0
    if pre_rep.integrated_lufs is not None and pre_rep.integrated_lufs > -65.0:
        gain_db = float(target_lufs) - float(pre_rep.integrated_lufs)
        gain_db = max(-24.0, min(28.0, gain_db))
    leveled = apply_gain_db(audio, gain_db)

    # 给 AAC 编码预留 0.35 dB 额外真峰值余量，确保 WAV 和 AAC 解码后均 <= -1.5 dBTP
    limiter_ceiling_db = min(float(true_peak_ceiling_dbtp) - 0.35, -1.85)
    limiter_linear = 10.0 ** (limiter_ceiling_db / 20.0)

    fd_raw, tmp_raw = tempfile.mkstemp(prefix="obs_m_raw_", suffix=".wav")
    fd_wav, tmp_wav = tempfile.mkstemp(prefix="obs_m_wav_", suffix=".wav", dir=str(wav_target.parent))
    tmp_m4a = None
    if m4a_target:
        fd_m4a, tmp_m4a = tempfile.mkstemp(prefix="obs_m_aac_", suffix=".m4a", dir=str(m4a_target.parent))
        os.close(fd_m4a)
    os.close(fd_raw)
    os.close(fd_wav)

    try:
        sf.write(tmp_raw, leveled.astype(np.float32), sr, subtype="FLOAT")

        def _render_wav_with_gain(extra_db: float, ceiling_lin: float) -> LoudnessReport:
            af_parts = []
            if abs(extra_db) >= 0.05:
                af_parts.append(f"volume={extra_db:.2f}dB")
            af_parts.append(
                f"alimiter=limit={ceiling_lin:.6f}:attack=3:release=40:level=false:asc=true"
            )
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                tmp_raw,
                "-af",
                ",".join(af_parts),
                "-ar",
                str(export_sr),
                "-ac",
                "1",
                "-c:a",
                "pcm_s24le",
                tmp_wav,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg 整轨限幅导出失败：{proc.stderr.strip()}")
            return measure_audio_file(tmp_wav)

        wav_rep = _render_wav_with_gain(0.0, limiter_linear)
        # 第二次迭代微调，使整轨综合响度严格落在 target ±0.3 LU 且真峰值不越限
        if wav_rep.integrated_lufs is not None and abs(wav_rep.integrated_lufs - target_lufs) > 0.35:
            delta_db = max(-6.0, min(6.0, target_lufs - wav_rep.integrated_lufs))
            wav_rep = _render_wav_with_gain(delta_db, limiter_linear)

        # 若真峰值仍高于上限，进一步收紧限幅器
        if wav_rep.true_peak_dbtp is not None and wav_rep.true_peak_dbtp > true_peak_ceiling_dbtp:
            tighter_db = limiter_ceiling_db - (wav_rep.true_peak_dbtp - true_peak_ceiling_dbtp) - 0.3
            wav_rep = _render_wav_with_gain(0.0, 10.0 ** (tighter_db / 20.0))

        aac_rep: Optional[LoudnessReport] = None
        if m4a_target and tmp_m4a:
            cmd_aac = [
                ffmpeg_bin,
                "-y",
                "-i",
                tmp_wav,
                "-ar",
                str(export_sr),
                "-ac",
                "1",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                tmp_m4a,
            ]
            proc_aac = subprocess.run(cmd_aac, capture_output=True, text=True)
            if proc_aac.returncode != 0:
                raise RuntimeError(f"FFmpeg AAC 试听导出失败：{proc_aac.stderr.strip()}")
            aac_rep = measure_audio_file(tmp_m4a)
            # 若 AAC 解码后真峰值超标，压低 0.5dB 重压一次
            if aac_rep.true_peak_dbtp is not None and aac_rep.true_peak_dbtp > true_peak_ceiling_dbtp:
                over = aac_rep.true_peak_dbtp - true_peak_ceiling_dbtp + 0.4
                cmd_aac2 = [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    tmp_wav,
                    "-af",
                    f"volume=-{over:.2f}dB,alimiter=limit={limiter_linear:.6f}:attack=3:release=40:level=false",
                    "-ar",
                    str(export_sr),
                    "-ac",
                    "1",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    tmp_m4a,
                ]
                subprocess.run(cmd_aac2, capture_output=True, text=True, check=True)
                aac_rep = measure_audio_file(tmp_m4a)

        # 原子落盘
        os.replace(tmp_wav, wav_target)
        if m4a_target and tmp_m4a:
            os.replace(tmp_m4a, m4a_target)

        return {
            "wav_path": str(wav_target),
            "m4a_path": str(m4a_target) if m4a_target else None,
            "wav_report": wav_rep.to_dict(),
            "aac_report": aac_rep.to_dict() if aac_rep else None,
            "initial_gain_db": round(gain_db, 2),
        }
    finally:
        for f in (tmp_raw, tmp_wav, tmp_m4a):
            if f and os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass
