"""声影 Studio 命令行工具 — 支持大模型提示词创意导演 + 原始音频一步克隆。"""

from __future__ import annotations

import argparse
import sys

from engine import DEFAULT_MODEL_ID, SUPPORTED_LANGUAGES, VoiceCloneEngine
from llm_director import DEFAULT_LOCAL_LLM_ID, LLMDirector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用阿里开源 Qwen 大模型 + Qwen3-TTS (MLX) 一步根据想法克隆声音",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--idea",
        "--prompt",
        dest="idea",
        default=None,
        help="给大模型的创意提示词（自动生成台词与语气描述，再直接克隆声音）",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LOCAL_LLM_ID,
        help="本地 AI 导演大模型 ID 或本地目录",
    )
    parser.add_argument(
        "--api-base-url",
        default="",
        help="可选：使用 OpenAI 兼容 API 时的 Base URL（填此项将切换为 API 模式）",
    )
    parser.add_argument("--api-model", default="", help="可选：OpenAI 兼容 API 模型名")
    parser.add_argument("--api-key", default="", help="可选：OpenAI 兼容 API Key（也可通过 OPENAI_API_KEY 传入）")
    parser.add_argument(
        "--ref",
        default=None,
        help="原始参考音频路径（wav/mp3/m4a/flac 等）；不传则自动根据语气描述用本地模型演绎",
    )
    parser.add_argument(
        "--ref-text",
        default="",
        help="原始音频对应的准确文字（强烈建议提供以获得最佳克隆还原度）",
    )
    parser.add_argument(
        "--tone",
        default="",
        help="自然语言语气描述（若提供了 --idea 且未填 --tone，则自动使用 AI 生成的语气）",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="需要朗读的目标台词（若提供了 --idea 可省略，由大模型自动撰写）",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="输出 WAV 文件路径（不填则自动保存到 outputs/ 目录）",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help="克隆模型 ID 或本地目录",
    )
    parser.add_argument(
        "--speaker",
        default="Vivian",
        help="未传 --ref 时的默认内置说话人（Vivian / Serena / Uncle_Fu / Dylan / Eric / Ryan / Aiden）",
    )
    parser.add_argument(
        "--lang",
        default="auto",
        choices=SUPPORTED_LANGUAGES,
        help="目标语言",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="无变调语速倍率（0.7~1.5）")
    parser.add_argument("--pause", type=float, default=0.18, help="换行段间停顿秒数")
    parser.add_argument(
        "--no-auto-rhythm",
        action="store_true",
        help="关闭跟随语气描述自动调节语速与停顿",
    )
    parser.add_argument("--temperature", type=float, default=None, help="可选：手动覆盖采样温度")
    parser.add_argument("--top-p", type=float, default=None, help="可选：手动覆盖 Top-P")
    parser.add_argument("--top-k", type=int, default=None, help="可选：手动覆盖 Top-K")
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="可选：手动覆盖重复惩罚系数",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    text = args.text
    tone = args.tone

    if args.idea:
        director = LLMDirector()
        backend_mode = "api" if args.api_base_url else "local"
        dres = director.direct(
            idea_prompt=args.idea,
            backend_mode=backend_mode,
            local_model_id=args.llm_model,
            api_base_url=args.api_base_url,
            api_key=args.api_key,
            api_model=args.api_model,
            release_local_after=True,
        )
        print(f"[AI 导演] {dres.backend} (耗时 {dres.elapsed:.2f}s)")
        print(f"[AI 语气] {dres.tone}")
        print(f"[AI 台词]\n{dres.script}\n")
        if not text:
            text = dres.script
        if not tone:
            tone = dres.tone

    if not text:
        print("[错误] 请提供 --text 台词，或提供 --idea 提示词让大模型自动生成。", file=sys.stderr)
        return 2

    engine = VoiceCloneEngine()
    res = engine.clone_with_tone(
        text=text,
        ref_audio=args.ref,
        ref_text=args.ref_text,
        tone_prompt=tone,
        model_id=args.model,
        lang_code=args.lang,
        manual_speed=args.speed,
        manual_pause=args.pause,
        auto_adjust_rhythm=not args.no_auto_rhythm,
        fallback_speaker=args.speaker,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        output_path=args.out,
    )
    print(f"[完成] {res['mode']}")
    print(f"[语气] {res['tone_summary']}")
    print(f"[输出] {res['path']} ({res['duration']:.1f}s, {res['sample_rate']} Hz, 耗时 {res['elapsed']:.2f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
