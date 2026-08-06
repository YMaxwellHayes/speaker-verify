from __future__ import annotations
import os
import sys
import click

# 等级预设配置
# pyannote/embedding 的余弦相似度分布比 ECAPA-TDNN 整体偏低，需单独校准阈值
#
# 阈值设计依据（基于实测数据分布）：
#   sim < 0.30  → 性别/年龄特征完全不同（男/女、小孩/老人）
#   sim 0.30-0.45 → 高度可疑，疑似不同人
#   sim 0.45-0.58 → 较可疑，可能不同人或录音条件极差
#   sim 0.58+    → 正常同一用户的合理波动范围
#
# L1 只抓最明显的特征差异（性别、年龄代际）
# L2 = L1 阈值 + 0.08（约 10% 更严格）
# L3 = L2 阈值 + 0.08（再 10% 更严格）
LEVEL_PRESETS = {
    1: {
        "threshold_ecapa": 0.42,
        "threshold_pyannote": 0.35,
        "denoise_mode": "auto",
        "use_diarization": False,
        "description": "宽松 — 仅检测性别、年龄代际等显著声纹特征差异（男/女、小孩/老人）",
    },
    2: {
        "threshold_ecapa": 0.50,
        "threshold_pyannote": 0.43,
        "denoise_mode": "auto",
        "use_diarization": False,
        "description": "标准 — 在 L1 基础上严格 10%，检测较明显的声纹差异",
    },
    3: {
        "threshold_ecapa": 0.58,
        "threshold_pyannote": 0.51,
        "denoise_mode": "always",
        "use_diarization": True,
        "description": "严格 — 在 L2 基础上再严格 10%，启用说话人分离 + 强制降噪（需 --hf-token）",
    },
}


@click.command()
@click.option("--input-dir", "-i", default=None, help="音频文件目录（递归扫描）")
@click.option("--file-list", "-f", default=None, help="文件路径列表（每行一个路径）")
@click.option("--output-dir", "-o", default=None, help="输出目录（flagged/ 子目录存放异常文件）")
@click.option("--report-path", "-r", default="report.json", show_default=True, help="JSON 报告输出路径")
@click.option("--level", "-l", default=None, type=click.Choice(["1", "2", "3"]),
              help="检测等级：1=宽松  2=标准  3=严格（设置后自动配置阈值/降噪/分离策略）")
@click.option("--threshold", "-t", default=None, type=float,
              help="手动指定余弦相似度阈值（0.1–0.99），覆盖 --level 默认值")
@click.option("--denoise", "denoise_mode", default=None,
              type=click.Choice(["auto", "always", "never"]),
              help="降噪策略，覆盖 --level 默认值")
@click.option("--copy-flagged", is_flag=True, default=False, help="复制异常文件到 flagged/（默认软链接）")
@click.option("--include-short", is_flag=True, default=False, help="强制处理时长 < 0.5s 的极短片段")
@click.option("--hf-token", default=None, envvar="HF_TOKEN",
              help="HuggingFace Token（Level 2 启用高精度嵌入，Level 3 必须）")
def main(input_dir, file_list, output_dir, report_path, level,
         threshold, denoise_mode, copy_flagged, include_short, hf_token):
    """声纹检测 — 判断一批音频文件是否来自同一说话人。

    \b
    检测等级：
      --level 1  宽松  阈值 0.65 | VAD | ECAPA-TDNN | 自动降噪
      --level 2  标准  阈值 0.72 | VAD | pyannote/embedding（需token）| 自动降噪
      --level 3  严格  阈值 0.80 | 说话人分离 | pyannote/embedding（需token）| 强制降噪

    \b
    示例：
      python cli.py -i /audio --level 1
      python cli.py -i /audio --level 3 --hf-token hf_xxx -o ./output

    \b
    退出码：
      0  全部一致
      1  检测到异常（不同说话人）
      2  无法判定（有效文件不足）
      3  致命错误
    """
    if not input_dir and not file_list:
        click.echo("错误：请指定 --input-dir 或 --file-list", err=True)
        sys.exit(3)

    token = hf_token or os.environ.get("HF_TOKEN")

    # 解析等级预设，手动参数优先覆盖
    if level:
        preset = LEVEL_PRESETS[int(level)]
        use_diarization = preset["use_diarization"]
        # 根据实际使用的模型选择对应阈值
        model_key = "threshold_pyannote" if token else "threshold_ecapa"
        final_threshold = threshold if threshold is not None else preset[model_key]
        final_denoise = denoise_mode if denoise_mode is not None else preset["denoise_mode"]

        model_label = "pyannote/embedding" if token else "ECAPA-TDNN"
        click.echo(f"检测等级 {level}：{preset['description']}")
        click.echo(f"  阈值={final_threshold}（{model_label} 校准值）| 降噪={final_denoise} | 说话人分离={'是' if use_diarization else '否'} | 嵌入模型={model_label}")

        if level == "3" and not token:
            click.echo("警告：Level 3 建议提供 --hf-token 以启用高精度嵌入和说话人分离", err=True)
    else:
        # 无等级时使用默认值或手动参数
        final_threshold = threshold if threshold is not None else 0.75
        final_denoise = denoise_mode if denoise_mode is not None else "auto"
        use_diarization = bool(token)  # 有 token 就自动开启分离

    if not 0.1 <= final_threshold <= 0.99:
        click.echo("错误：阈值须在 0.1–0.99 之间", err=True)
        sys.exit(3)

    from pipeline import run
    code = run(
        input_dir=input_dir,
        file_list=file_list,
        output_dir=output_dir,
        report_path=report_path,
        threshold=final_threshold,
        denoise_mode=final_denoise,
        copy_flagged=copy_flagged,
        include_short=include_short,
        hf_token=token,
        use_diarization=use_diarization,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
