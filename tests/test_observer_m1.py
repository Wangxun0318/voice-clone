"""AI 观察者模式 · 里程碑一自动化验收测试（使用合成测试信号，完全离线可重复）。"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from observer_dsp import (
    apply_mechanical_texture,
    compress_pitch_contour,
    measure_audio_file,
    measure_slow_f0_std_semitones,
    sha256_file,
)
from observer_pipeline import (
    ObserverConfig,
    SegmentItem,
    generate_run_id,
    render_ab_comparison_bundle,
    render_observer_project,
    safe_run_dir,
)


def _synth_voiced_speech(
    duration_sec: float = 2.6,
    sr: int = 24000,
    base_hz: float = 155.0,
    slow_mod_semitones: float = 3.2,
    amp: float = 0.08,
) -> np.ndarray:
    """合成带慢速句调起伏与谐波结构的测试人声信号（无外部依赖）。"""
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # 慢速语调起伏（0.65 Hz）+ 快速音节微起伏（4.5 Hz）
    semi_curve = slow_mod_semitones * np.sin(2.0 * np.pi * 0.65 * t) + 0.6 * np.sin(
        2.0 * np.pi * 4.5 * t
    )
    inst_f0 = base_hz * np.power(2.0, semi_curve / 12.0)
    phase = 2.0 * np.pi * np.cumsum(inst_f0) / float(sr)

    # 多谐波模拟声带源
    sig = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.18 * np.sin(3.0 * phase)
        + 0.10 * np.sin(4.0 * phase)
        + 0.05 * np.sin(5.0 * phase)
    )
    # 模拟自然起音/尾韵包络
    env = np.ones(n, dtype=np.float64)
    fade = int(sr * 0.08)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    return (sig * env * amp).astype(np.float64)


class TestObserverMilestone1(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="obs_test_"))
        self.src_dir = self.tmp_dir / "src"
        self.out_dir = self.tmp_dir / "out"
        self.src_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # 构造 3 段合成音频：观察者(-30 LUFS 偏小)、儿子(-16 LUFS 较响)、母亲(-22 LUFS)
        self.wav_obs = self.src_dir / "01_observer.wav"
        self.wav_son = self.src_dir / "02_son.wav"
        self.wav_mom = self.src_dir / "03_mom.wav"
        sf.write(str(self.wav_obs), _synth_voiced_speech(2.8, 24000, 150.0, 3.2, 0.04), 24000)
        sf.write(str(self.wav_son), _synth_voiced_speech(1.8, 24000, 260.0, 2.0, 0.22), 24000)
        sf.write(str(self.wav_mom), _synth_voiced_speech(2.0, 24000, 210.0, 2.2, 0.12), 24000)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_pitch_contour_bypass_and_compression(self) -> None:
        sr = 24000
        sig = _synth_voiced_speech(2.6, sr, base_hz=155.0, slow_mod_semitones=3.2, amp=0.15)
        bypassed = compress_pitch_contour(sig, sr, 0.0)
        np.testing.assert_allclose(sig, bypassed, atol=1e-12)

        std_before, base_before = measure_slow_f0_std_semitones(sig, sr)
        compressed = compress_pitch_contour(sig, sr, 30.0)
        std_after, base_after = measure_slow_f0_std_semitones(compressed, sr)

        self.assertGreater(std_before, 1.0)
        self.assertLess(std_after, std_before * 0.88, f"慢速起伏未减小: {std_before} -> {std_after}")
        # 基准音高保持在本人原音高附近（严禁整体降调冒充）
        self.assertLess(abs(base_after - base_before), 8.0, f"基准音高漂移过大: {base_before} -> {base_after}")

    def test_mechanical_bypass_and_real_difference(self) -> None:
        sr = 24000
        sig = _synth_voiced_speech(2.0, sr, base_hz=150.0, amp=0.15)
        m0 = apply_mechanical_texture(sig, sr, 0.0)
        np.testing.assert_allclose(sig, m0, atol=1e-12)

        m30 = apply_mechanical_texture(sig, sr, 30.0)
        sig_rms = float(np.sqrt(np.mean(sig ** 2)))
        diff_rms = float(np.sqrt(np.mean((m30 - m0) ** 2)))
        self.assertGreater(diff_rms / sig_rms, 0.04, "机械感 0 与 30 之间相对差异过小")
        self.assertTrue(np.all(np.isfinite(m30)))

    def test_role_isolation_and_source_immutability(self) -> None:
        orig_hashes = {p: sha256_file(p) for p in (self.wav_obs, self.wav_son, self.wav_mom)}
        segs = [
            SegmentItem(1, str(self.wav_obs), role="观察者", pause_after=0.25),
            SegmentItem(2, str(self.wav_son), role="儿子", pause_after=0.35, locked=True),
            SegmentItem(3, str(self.wav_mom), role="母亲", pause_after=0.0, locked=True),
        ]

        r0 = render_observer_project(
            segs,
            ObserverConfig(render_mode="observer", pitch_compress_pct=0.0, mechanical_pct=0.0),
            project_name="role_test",
            output_base_dir=self.out_dir,
            export_aac=False,
        )
        r30 = render_observer_project(
            segs,
            ObserverConfig(render_mode="observer", pitch_compress_pct=25.0, mechanical_pct=30.0),
            project_name="role_test",
            output_base_dir=self.out_dir,
            export_aac=False,
        )

        # 原始文件绝未被修改
        for p, h in orig_hashes.items():
            self.assertEqual(sha256_file(p), h)

        s0 = {s["role"]: s["track_pcm16_sha256"] for s in r0["segments"]}
        s30 = {s["role"]: s["track_pcm16_sha256"] for s in r30["segments"]}

        # 儿子与母亲独立分轨 PCM 严格不变
        self.assertEqual(s0["儿子"], s30["儿子"])
        self.assertEqual(s0["母亲"], s30["母亲"])
        # 观察者分轨真实发生变化
        self.assertNotEqual(s0["观察者"], s30["观察者"])

    def test_ab_equal_loudness_and_true_peak_safety(self) -> None:
        segs = [
            SegmentItem(1, str(self.wav_obs), role="观察者", pause_after=0.25),
            SegmentItem(2, str(self.wav_son), role="儿子", pause_after=0.35, locked=True),
            SegmentItem(3, str(self.wav_mom), role="母亲", pause_after=0.0, locked=True),
        ]
        cfg = ObserverConfig.from_preset("AI 观察者（初始）")
        bundle = render_ab_comparison_bundle(
            segs, cfg, project_name="ab_safety", output_base_dir=self.out_dir, export_aac=True
        )

        loud_wav = bundle["loudness_only"]["master"]["wav_report"]
        obs_wav = bundle["observer"]["master"]["wav_report"]
        obs_aac = bundle["observer"]["master"]["aac_report"]

        # 综合响度在 -16 ± 1 LUFS
        self.assertAlmostEqual(loud_wav["integrated_lufs"], -16.0, delta=1.0)
        self.assertAlmostEqual(obs_wav["integrated_lufs"], -16.0, delta=1.0)
        # 仅调响与观察者综合响度差 <= 0.5 LU
        self.assertLessEqual(abs(loud_wav["integrated_lufs"] - obs_wav["integrated_lufs"]), 0.5)

        # WAV 和 AAC 解码后真峰值均 <= -1.5 dBTP
        self.assertLessEqual(loud_wav["true_peak_dbtp"], -1.5)
        self.assertLessEqual(obs_wav["true_peak_dbtp"], -1.5)
        self.assertIsNotNone(obs_aac)
        self.assertLessEqual(obs_aac["true_peak_dbtp"], -1.5)

        # WAV 导出规格为 48kHz 单声道 24-bit
        info = sf.info(bundle["observer"]["mix_wav"])
        self.assertEqual(info.samplerate, 48000)
        self.assertEqual(info.channels, 1)
        self.assertEqual(info.subtype, "PCM_24")

    def test_fault_handling_and_path_safety(self) -> None:
        # 路径越界防护
        d = safe_run_dir("../../etc/passwd", base_dir=self.out_dir)
        self.assertTrue(d.resolve().is_relative_to(self.out_dir.resolve()))
        # 同秒并发不同 run_id
        ids = {generate_run_id() for _ in range(10)}
        self.assertEqual(len(ids), 10)

        # 损坏与纯静音 WAV 跳过且不标为完整成品
        bad_wav = self.src_dir / "corrupt.wav"
        bad_wav.write_bytes(b"not a valid wav")
        silent_wav = self.src_dir / "silent.wav"
        sf.write(str(silent_wav), np.zeros(24000, dtype=np.float32), 24000)

        segs = [
            SegmentItem(1, str(self.wav_obs), role="观察者", pause_after=0.25),
            SegmentItem(2, str(bad_wav), role="观察者", pause_after=0.25),
            SegmentItem(3, str(silent_wav), role="观察者", pause_after=0.0),
        ]
        res = render_observer_project(
            segs,
            ObserverConfig.from_preset("AI 观察者（初始）"),
            project_name="fault_test",
            output_base_dir=self.out_dir,
            export_aac=False,
        )
        self.assertFalse(res["complete"])
        self.assertEqual(len(res["errors"]), 2)

    def test_legacy_ui_and_engine_compatibility(self) -> None:
        import app
        from engine import parse_tone_instruction

        plan = parse_tone_instruction("低沉严肃，慢慢说")
        self.assertLess(plan.speed, 1.0)
        demo = app.build_ui()
        self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
