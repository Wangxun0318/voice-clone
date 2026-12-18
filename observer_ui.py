"""AI 观察者模式 · Gradio 增量 UI 面板（里程碑一：已有 WAV 精修、角色隔离与等响度 A/B 试听）。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import gradio as gr
import numpy as np
import soundfile as sf

from observer_dsp import check_dsp_capabilities, measure_audio_file
from observer_pipeline import (
    DEFAULT_OBSERVER_PRESET,
    EP001_SOURCE_DIR,
    OBSERVER_OUTPUTS_DIR,
    OBSERVER_PRESETS,
    PERFORMANCE_TIPS,
    ObserverConfig,
    SegmentItem,
    build_ep001_segments,
    render_ab_comparison_bundle,
)


def _segments_to_table(segments: List[SegmentItem], rendered_meta: Optional[List[Dict]] = None) -> List[List[object]]:
    meta_by_order = {int(m["order"]): m for m in (rendered_meta or [])}
    rows: List[List[object]] = []
    for idx, seg in enumerate(segments, start=1):
        m = meta_by_order.get(idx, {})
        raw_lufs = m.get("raw_loudness", {}).get("integrated_lufs", "—")
        trk_lufs = m.get("track_loudness", {}).get("integrated_lufs", "—")
        dur = m.get("duration_sec", "—")
        status = m.get("status", "待渲染")
        rows.append(
            [
                idx,
                Path(seg.source_path).name,
                seg.role,
                seg.pause_after if seg.pause_after is not None else 0.25,
                dur,
                raw_lufs,
                trk_lufs,
                "锁定(对白)" if seg.locked else status,
            ]
        )
    return rows


def _segment_choices(segments: List[SegmentItem]) -> List[str]:
    return [f"{i:02d} · {s.role} · {Path(s.source_path).name}" for i, s in enumerate(segments, start=1)]


def _extract_audio_for_scope(
    bundle: Optional[Dict[str, Dict[str, object]]],
    version_key: str,
    scope: str,
    selected_idx_1based: int,
) -> Optional[str]:
    """根据版本（raw / loudness_only / observer）与播放范围（整集 / 本句 / 前后各一句）返回播放音频路径。"""
    if not bundle or version_key not in bundle:
        return None
    res = bundle[version_key]
    if scope == "整集":
        return str(res["mix_wav"]) if res.get("mix_wav") else None

    segs = [s for s in res.get("segments", []) if s.get("status") == "ok" and s.get("track_path")]
    if not segs:
        return None
    target_order = max(1, min(len(segs), int(selected_idx_1based)))

    if scope == "当前句":
        for s in segs:
            if int(s["order"]) == target_order:
                return str(s["track_path"])
        return str(segs[target_order - 1]["track_path"])

    # 前后各一句：拼接 [target-1, target, target+1]
    chosen = [s for s in segs if abs(int(s["order"]) - target_order) <= 1]
    if not chosen:
        return None
    chunks = []
    sr = 24000
    for idx_c, s in enumerate(chosen):
        data, s_sr = sf.read(str(s["track_path"]), dtype="float32")
        sr = int(s_sr)
        chunks.append(data)
        if idx_c < len(chosen) - 1:
            pause = float(s.get("inserted_silence_sec", 0.25))
            if pause > 0:
                chunks.append(np.zeros(int(round(pause * sr)), dtype=np.float32))
    out_dir = Path(str(res["run_dir"]))
    preview_ctx = out_dir / f"ctx_{version_key}_{target_order:02d}.wav"
    sf.write(str(preview_ctx), np.concatenate(chunks, axis=0), sr, subtype="PCM_24")
    return str(preview_ctx)


def _format_ab_report(bundle: Dict[str, Dict[str, object]]) -> str:
    def _line(label: str, key: str) -> str:
        r = bundle[key]
        wr = r["master"]["wav_report"]
        ar = r["master"].get("aac_report")
        aac_str = (
            f" | AAC: {ar['integrated_lufs']} LUFS / {ar['true_peak_dbtp']} dBTP"
            if ar
            else ""
        )
        return (
            f"• <strong>{label}</strong>：WAV {wr['integrated_lufs']} LUFS / 真峰值 {wr['true_peak_dbtp']} dBTP"
            f"（时长 {wr['duration_sec']}s）{aac_str}<br/>"
            f"&nbsp;&nbsp;清单：<code>{r['manifest_path']}</code>"
        )

    loud_i = bundle["loudness_only"]["master"]["wav_report"]["integrated_lufs"]
    obs_i = bundle["observer"]["master"]["wav_report"]["integrated_lufs"]
    diff_lu = abs(float(loud_i) - float(obs_i)) if (loud_i is not None and obs_i is not None) else 0.0

    lines = [
        _line("原始电平", "raw"),
        _line("仅调响", "loudness_only"),
        _line("AI 观察者", "observer"),
        f"• <strong>等响度校验</strong>：仅调响与观察者综合响度差 <code>{diff_lu:.2f} LU</code>（验收阈值 ≤ 0.50 LU）",
    ]
    return '<div class="status-panel status-ok"><strong>渲染完成（同一干声 A/B 对比，未调用 TTS）</strong><br/>' + "<br/>".join(lines) + "</div>"


def build_observer_tab() -> None:
    """在现有 Gradio Blocks 中挂载「AI 观察者模式」标签页。"""
    caps = check_dsp_capabilities()
    default_preset = OBSERVER_PRESETS[DEFAULT_OBSERVER_PRESET]

    segments_state = gr.State([])
    bundle_state = gr.State(None)

    gr.HTML(
        f"""
        <div class="studio-card" style="margin-bottom:14px;">
          <div class="card-step">
            <div class="card-step-left">
              <span class="step-num step-num-ai">AI 观察者</span>
              <span class="step-title">里程碑一 · 已有 WAV 声音方向验证（角色隔离 · 起伏收敛 · 机械感 · EBU R128 响度复测）</span>
            </div>
            <span class="step-hint">FFmpeg ebur128: {'可用' if caps['ebur128'] else '不可用'} · 起伏收敛: 可用 · 呼吸弱化: 里程碑二待验证(已禁用)</span>
          </div>
          <div style="font-size:12.5px;color:#475569;line-height:1.6;">
            {PERFORMANCE_TIPS}
          </div>
        </div>
        """
    )

    with gr.Row(equal_height=False):
        # 左侧：素材导入与段落控制
        with gr.Column(scale=6):
            with gr.Group(elem_classes=["studio-card"]):
                gr.HTML(
                    """
                    <div class="card-step">
                      <div class="card-step-left">
                        <span class="step-num">1</span>
                        <span class="step-title">素材导入与顺序管理（只读，绝不修改原始音频）</span>
                      </div>
                      <span class="step-hint">按录入顺序拼接 · 禁止字典序</span>
                    </div>
                    """
                )
                with gr.Row():
                    project_name_input = gr.Textbox(
                        label="项目名称",
                        value="EP001-留一盏灯",
                        scale=2,
                    )
                    load_ep001_btn = gr.Button(
                        "一键加载 EP001（11段只读）",
                        variant="primary",
                        scale=2,
                    )
                upload_wavs = gr.File(
                    label="或导入多段 WAV（按选择顺序排列）",
                    file_count="multiple",
                    file_types=[".wav"],
                )
                seg_table = gr.Dataframe(
                    headers=["序号", "文件名", "角色", "段后停顿(s)", "时长(s)", "原始LUFS", "渲染LUFS", "状态"],
                    datatype=["number", "str", "str", "number", "str", "str", "str", "str"],
                    interactive=False,
                    label="当前段落清单（母子对白默认锁定内容，仅参与透明响度匹配）",
                )
                with gr.Row():
                    selected_seg_dd = gr.Dropdown(
                        choices=[],
                        label="选中段落（用于修改角色/停顿或单句试听）",
                        scale=3,
                    )
                    seg_role_dd = gr.Dropdown(
                        choices=["观察者", "儿子", "母亲", "其他对白"],
                        value="观察者",
                        label="角色",
                        scale=1,
                    )
                    seg_pause_num = gr.Number(
                        value=0.25,
                        minimum=0.0,
                        maximum=3.0,
                        step=0.05,
                        label="段后停顿(s)",
                        scale=1,
                    )
                    update_seg_btn = gr.Button("更新本句", scale=1)

        # 右侧：声音控制与同位置 A/B 试听
        with gr.Column(scale=5):
            with gr.Group(elem_classes=["studio-card"]):
                gr.HTML(
                    """
                    <div class="card-step">
                      <div class="card-step-left">
                        <span class="step-num">2</span>
                        <span class="step-title">声音参数控制（真实生效 · 只需重新渲染）</span>
                      </div>
                      <span class="step-hint">母子分轨不受机械感/起伏收敛影响</span>
                    </div>
                    """
                )
                preset_dd = gr.Dropdown(
                    choices=list(OBSERVER_PRESETS.keys()),
                    value=DEFAULT_OBSERVER_PRESET,
                    label="可比较预设",
                )
                with gr.Row():
                    pitch_slider = gr.Slider(
                        0.0, 40.0, value=float(default_preset["pitch_compress_pct"]), step=1.0,
                        label="音高起伏收敛（%，0=完全旁路，保留基准音高与声调）",
                    )
                    mech_slider = gr.Slider(
                        0.0, 100.0, value=float(default_preset["mechanical_pct"]), step=1.0,
                        label="机械感（%，0=完全旁路）",
                    )
                with gr.Row():
                    target_lufs_slider = gr.Slider(
                        -22.0, -14.0, value=-16.0, step=0.5,
                        label="整轨响度目标（LUFS，真峰值上限 -1.5 dBTP）",
                    )
                    speed_slider = gr.Slider(
                        0.85, 1.15, value=float(default_preset["speed"]), step=0.01,
                        label="语速（仅开启下方开关时对已有 WAV 生效）",
                    )
                with gr.Row():
                    apply_speed_cb = gr.Checkbox(
                        label="对已导入 WAV 应用语速（默认关闭，防止二次变速）",
                        value=False,
                    )
                    breath_dd = gr.Dropdown(
                        choices=["关闭（里程碑二待验证，当前禁用）"],
                        value="关闭（里程碑二待验证，当前禁用）",
                        interactive=False,
                        label="呼吸弱化",
                    )

                with gr.Row():
                    render_three_btn = gr.Button(
                        "渲染三句 A/B（01 / 05 / 11）",
                        elem_classes=["secondary-ai-btn"],
                        scale=2,
                    )
                    render_full_btn = gr.Button(
                        "渲染整集 A/B（原始 / 仅调响 / 观察者）",
                        variant="primary",
                        elem_classes=["primary-clone-btn"],
                        scale=3,
                    )

            with gr.Group(elem_classes=["studio-card"]):
                gr.HTML(
                    """
                    <div class="card-step">
                      <div class="card-step-left">
                        <span class="step-num">3</span>
                        <span class="step-title">同位置 A/B 切换试听与实测报告</span>
                      </div>
                      <span class="step-hint">默认等响度比较 · 另可切原始电平</span>
                    </div>
                    """
                )
                with gr.Row():
                    ab_version_radio = gr.Radio(
                        choices=[("观察者", "observer"), ("仅调响", "loudness_only"), ("原始电平", "raw")],
                        value="observer",
                        label="试听版本",
                    )
                    ab_scope_radio = gr.Radio(
                        choices=["整集", "当前句", "前后各一句"],
                        value="整集",
                        label="播放范围",
                    )
                ab_audio_player = gr.Audio(label="A/B 试听播放器", type="filepath", show_label=False)
                ab_status_html = gr.HTML(
                    f'<div class="status-panel status-ok"><strong>就绪</strong><br/>点击「一键加载 EP001」即可只读导入 11 段素材并生成等响度 A/B 对比。<br/>输出目录：{OBSERVER_OUTPUTS_DIR}</div>'
                )

    # ==================== 事件绑定 ====================
    def on_preset_change(preset_name: str):
        p = OBSERVER_PRESETS.get(preset_name, OBSERVER_PRESETS[DEFAULT_OBSERVER_PRESET])
        return float(p["pitch_compress_pct"]), float(p["mechanical_pct"]), float(p["speed"])

    def on_load_ep001():
        if not EP001_SOURCE_DIR.exists():
            return (
                [],
                [],
                gr.update(choices=[], value=None),
                f'<div class="status-panel status-err"><strong>未找到 EP001 目录</strong><br/>{EP001_SOURCE_DIR}</div>',
            )
        segs = build_ep001_segments(EP001_SOURCE_DIR)
        choices = _segment_choices(segs)
        return (
            segs,
            _segments_to_table(segs),
            gr.update(choices=choices, value=choices[0] if choices else None),
            f'<div class="status-panel status-ok"><strong>已只读加载 EP001（共 {len(segs)} 段，9 段观察者 + 儿子 + 母亲）</strong><br/>未导入 配音混音V1，原始文件只读保护。</div>',
        )

    def on_upload_wavs(files):
        if not files:
            return [], [], gr.update(choices=[], value=None), gr.update()
        segs: List[SegmentItem] = []
        for idx, f in enumerate(files, start=1):
            p = Path(f.name if hasattr(f, "name") else str(f))
            role = "儿子" if "儿子" in p.stem else ("母亲" if "母亲" in p.stem else "观察者")
            segs.append(
                SegmentItem(
                    index=idx,
                    source_path=str(p),
                    role=role,
                    pause_after=0.0 if idx == len(files) else 0.25,
                    locked=(role != "观察者"),
                    is_imported_wav=True,
                )
            )
        choices = _segment_choices(segs)
        return (
            segs,
            _segments_to_table(segs),
            gr.update(choices=choices, value=choices[0] if choices else None),
            f'<div class="status-panel status-ok"><strong>已按录入顺序载入 {len(segs)} 段 WAV</strong><br/>请核对角色分配后再点击渲染。</div>',
        )

    def on_update_segment(segs: List[SegmentItem], choice: str, role: str, pause_val: float):
        if not segs or not choice:
            return segs, _segments_to_table(segs), gr.update()
        idx = int(choice.split("·")[0].strip()) - 1
        if 0 <= idx < len(segs):
            segs[idx].role = role
            segs[idx].pause_after = max(0.0, min(3.0, float(pause_val or 0.0)))
            segs[idx].locked = role != "观察者"
        choices = _segment_choices(segs)
        return segs, _segments_to_table(segs), gr.update(choices=choices, value=choices[idx])

    def _run_render(
        segs: List[SegmentItem],
        project_name: str,
        preset_name: str,
        pitch_pct: float,
        mech_pct: float,
        target_lufs: float,
        speed: float,
        apply_speed: bool,
        ab_version: str,
        ab_scope: str,
        selected_choice: str,
        three_only: bool,
    ):
        if not segs:
            return (
                None,
                None,
                gr.update(),
                '<div class="status-panel status-err"><strong>请先加载素材</strong><br/>点击「一键加载 EP001」或上传 WAV。</div>',
            )
        target_segs = segs
        proj_tag = project_name or "EP001"
        if three_only and len(segs) >= 11:
            # 需求第 5 节三句验收：01 凌晨两点、05 根据厨房记录、11 我起来喝水
            target_segs = [segs[0], segs[4], segs[10]]
            proj_tag = f"{proj_tag}_三句对比"

        cfg = ObserverConfig(
            preset_name=preset_name,
            render_mode="observer",
            speed=float(speed),
            apply_speed_to_imported=bool(apply_speed),
            pitch_compress_pct=float(pitch_pct),
            mechanical_pct=float(mech_pct),
            target_lufs=float(target_lufs),
            true_peak_dbtp=-1.5,
        )
        try:
            bundle = render_ab_comparison_bundle(
                target_segs,
                cfg,
                project_name=proj_tag,
                export_aac=True,
            )
            sel_idx = int(selected_choice.split("·")[0].strip()) if selected_choice else 1
            if three_only:
                sel_idx = 1
            audio_path = _extract_audio_for_scope(bundle, ab_version, ab_scope, sel_idx)
            table_rows = _segments_to_table(target_segs, bundle["observer"]["segments"])
            return bundle, audio_path, table_rows, _format_ab_report(bundle)
        except Exception as exc:
            return (
                None,
                None,
                gr.update(),
                f'<div class="status-panel status-err"><strong>渲染失败</strong><br/>{exc}</div>',
            )

    def on_switch_ab(bundle, version_key: str, scope: str, selected_choice: str):
        sel_idx = int(selected_choice.split("·")[0].strip()) if selected_choice else 1
        return _extract_audio_for_scope(bundle, version_key, scope, sel_idx)

    preset_dd.change(fn=on_preset_change, inputs=[preset_dd], outputs=[pitch_slider, mech_slider, speed_slider])
    load_ep001_btn.click(
        fn=on_load_ep001,
        inputs=[],
        outputs=[segments_state, seg_table, selected_seg_dd, ab_status_html],
    )
    upload_wavs.change(
        fn=on_upload_wavs,
        inputs=[upload_wavs],
        outputs=[segments_state, seg_table, selected_seg_dd, ab_status_html],
    )
    update_seg_btn.click(
        fn=on_update_segment,
        inputs=[segments_state, selected_seg_dd, seg_role_dd, seg_pause_num],
        outputs=[segments_state, seg_table, selected_seg_dd],
    )
    render_three_btn.click(
        fn=lambda *a: _run_render(*a, three_only=True),
        inputs=[
            segments_state,
            project_name_input,
            preset_dd,
            pitch_slider,
            mech_slider,
            target_lufs_slider,
            speed_slider,
            apply_speed_cb,
            ab_version_radio,
            ab_scope_radio,
            selected_seg_dd,
        ],
        outputs=[bundle_state, ab_audio_player, seg_table, ab_status_html],
    )
    render_full_btn.click(
        fn=lambda *a: _run_render(*a, three_only=False),
        inputs=[
            segments_state,
            project_name_input,
            preset_dd,
            pitch_slider,
            mech_slider,
            target_lufs_slider,
            speed_slider,
            apply_speed_cb,
            ab_version_radio,
            ab_scope_radio,
            selected_seg_dd,
        ],
        outputs=[bundle_state, ab_audio_player, seg_table, ab_status_html],
    )
    ab_version_radio.change(
        fn=on_switch_ab,
        inputs=[bundle_state, ab_version_radio, ab_scope_radio, selected_seg_dd],
        outputs=[ab_audio_player],
    )
    ab_scope_radio.change(
        fn=on_switch_ab,
        inputs=[bundle_state, ab_version_radio, ab_scope_radio, selected_seg_dd],
        outputs=[ab_audio_player],
    )
