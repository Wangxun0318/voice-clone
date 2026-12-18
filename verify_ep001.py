"""使用 EP001 真实 11 段只读素材执行里程碑一端到端验收与对比报告生成。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from observer_dsp import sha256_file
from observer_pipeline import (
    EP001_SOURCE_DIR,
    ObserverConfig,
    build_ep001_segments,
    render_ab_comparison_bundle,
    render_observer_project,
)


def main() -> None:
    segs = build_ep001_segments(EP001_SOURCE_DIR)
    orig_hashes = {s.source_path: sha256_file(s.source_path) for s in segs}

    print(f"[EP001] 已加载 {len(segs)} 段只读素材（9 段观察者 + 儿子 + 母亲）")

    # 1. 整集 A/B（原始电平 / 仅调响 / AI 观察者初始）
    cfg_initial = ObserverConfig.from_preset("AI 观察者（初始）")
    full_bundle = render_ab_comparison_bundle(
        segs,
        cfg_initial,
        project_name="EP001-留一盏灯-整集",
        export_aac=True,
    )

    # 2. 整集对照：系统记录（起伏 25% / 机械感 18%）
    cfg_sys = ObserverConfig.from_preset("系统记录")
    sys_res = render_observer_project(
        segs,
        cfg_sys,
        project_name="EP001-留一盏灯-整集_system_record",
        export_aac=True,
    )

    # 3. 三句对比（01 凌晨两点 / 05 根据厨房记录 / 11 我起来喝水）
    three_segs = [segs[0], segs[4], segs[10]]
    three_bundle = render_ab_comparison_bundle(
        three_segs,
        cfg_initial,
        project_name="EP001-留一盏灯-三句对比",
        export_aac=True,
    )

    # 校验 1：原始音频 100% 未被修改
    for path, before_h in orig_hashes.items():
        after_h = sha256_file(path)
        assert before_h == after_h, f"原始文件被意外修改: {path}"

    # 校验 2：母子独立分轨 PCM 在 机械感 10% (AI观察者) vs 18% (系统记录) 下完全一致
    obs_tracks = {s["role"]: s["track_pcm16_sha256"] for s in full_bundle["observer"]["segments"] if s["role"] != "观察者"}
    sys_tracks = {s["role"]: s["track_pcm16_sha256"] for s in sys_res["segments"] if s["role"] != "观察者"}
    son_unchanged = obs_tracks["儿子"] == sys_tracks["儿子"]
    mom_unchanged = obs_tracks["母亲"] == sys_tracks["母亲"]

    summary = {
        "source_files_unchanged": True,
        "role_isolation_son_pcm_identical": son_unchanged,
        "role_isolation_mom_pcm_identical": mom_unchanged,
        "full_episode": {
            "raw": {
                "mix_wav": full_bundle["raw"]["mix_wav"],
                "manifest": full_bundle["raw"]["manifest_path"],
                "wav_report": full_bundle["raw"]["master"]["wav_report"],
            },
            "loudness_only": {
                "mix_wav": full_bundle["loudness_only"]["mix_wav"],
                "preview_m4a": full_bundle["loudness_only"]["preview_m4a"],
                "manifest": full_bundle["loudness_only"]["manifest_path"],
                "wav_report": full_bundle["loudness_only"]["master"]["wav_report"],
                "aac_report": full_bundle["loudness_only"]["master"]["aac_report"],
            },
            "observer_initial": {
                "mix_wav": full_bundle["observer"]["mix_wav"],
                "preview_m4a": full_bundle["observer"]["preview_m4a"],
                "manifest": full_bundle["observer"]["manifest_path"],
                "wav_report": full_bundle["observer"]["master"]["wav_report"],
                "aac_report": full_bundle["observer"]["master"]["aac_report"],
            },
            "system_record": {
                "mix_wav": sys_res["mix_wav"],
                "preview_m4a": sys_res["preview_m4a"],
                "manifest": sys_res["manifest_path"],
                "wav_report": sys_res["master"]["wav_report"],
                "aac_report": sys_res["master"]["aac_report"],
            },
        },
        "three_lines": {
            "loudness_only": {
                "mix_wav": three_bundle["loudness_only"]["mix_wav"],
                "wav_report": three_bundle["loudness_only"]["master"]["wav_report"],
            },
            "observer_initial": {
                "mix_wav": three_bundle["observer"]["mix_wav"],
                "wav_report": three_bundle["observer"]["master"]["wav_report"],
            },
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
