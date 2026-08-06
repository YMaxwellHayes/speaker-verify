from __future__ import annotations
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from scorer import ScoringResult, FileScore


def _verdict_overall(scores: List[FileScore]) -> str:
    usable = [s for s in scores if s.is_anomaly is not None]
    if not usable:
        return "INDETERMINATE"
    if any(s.is_anomaly for s in usable):
        return "INCONSISTENT"
    return "CONSISTENT"


def build_json_report(
    result: ScoringResult,
    total_files: int,
    model: str,
    threshold: float,
) -> dict:
    verdict = _verdict_overall(result.scores)
    anomalous = sum(1 for s in result.scores if s.is_anomaly)
    skipped = sum(1 for s in result.scores if s.is_anomaly is None)

    report = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "verdict": verdict,
            "total_files": total_files,
            "usable_files": result.n_embeddings_used,
            "anomalous_files": anomalous,
            "skipped_files": skipped,
            "threshold_used": threshold,
            "low_sample_warning": result.n_embeddings_used < 5,
        },
        "files": [],
        "centroid_stats": {
            "embeddings_used": result.n_embeddings_used,
            "embeddings_trimmed_in_robust_pass": result.n_trimmed,
            "mean_similarity": result.mean_sim,
            "std_similarity": result.std_sim,
            "min_similarity": result.min_sim,
            "max_similarity": result.max_sim,
        },
    }

    for s in result.scores:
        report["files"].append({
            "path": s.path,
            "similarity_to_centroid": s.similarity,
            "confidence_score": s.confidence_score,
            "dbscan_label": s.dbscan_label,
            "is_anomaly": s.is_anomaly,
            "verdict": s.verdict,
            "flags": s.flags,
        })

    return report


def write_json(report: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def write_flagged(scores: List[FileScore], output_dir: str, copy: bool = False) -> None:
    flagged_dir = Path(output_dir) / "flagged"
    flagged_dir.mkdir(parents=True, exist_ok=True)
    manifest_lines = []

    for s in scores:
        if not s.is_anomaly:
            continue
        src = Path(s.path)
        dst = flagged_dir / src.name
        if copy:
            shutil.copy2(src, dst)
        else:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src.resolve())
        manifest_lines.append(
            f"{s.path} | sim={s.similarity} | conf={s.confidence_score}% | {','.join(s.flags)}"
        )

    manifest_path = flagged_dir / "flagged_manifest.txt"
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("\n".join(manifest_lines))


def print_rich(report: dict) -> None:
    try:
        from rich.console import Console
        from rich.table import Table
        from rich import box

        console = Console()
        meta = report["metadata"]

        verdict_color = {"CONSISTENT": "green", "INCONSISTENT": "red", "INDETERMINATE": "yellow"}.get(
            meta["verdict"], "white"
        )

        console.print()
        console.print(f"[bold]声纹检测报告[/bold]  [{verdict_color}]{meta['verdict']}[/{verdict_color}]")
        console.print(
            f"  总文件: {meta['total_files']}  |  有效: {meta['usable_files']}  "
            f"|  [red]异常: {meta['anomalous_files']}[/red]  |  跳过: {meta['skipped_files']}"
        )
        console.print(f"  阈值: {meta['threshold_used']}  |  模型: {meta['model']}")
        if meta.get("low_sample_warning"):
            console.print("[yellow]  警告：有效样本数 < 5，置信度较低[/yellow]")
        console.print()

        table = Table(box=box.SIMPLE_HEAVY, show_lines=False)
        table.add_column("文件", style="dim", max_width=50, overflow="fold")
        table.add_column("相似度", justify="right")
        table.add_column("置信度%", justify="right")
        table.add_column("判断", justify="center")
        table.add_column("标记")

        for f in report["files"]:
            sim = f"{f['similarity_to_centroid']:.3f}" if f["similarity_to_centroid"] is not None else "-"
            conf = f"{f['confidence_score']:.1f}" if f["confidence_score"] is not None else "-"
            flags = ", ".join(f["flags"]) if f["flags"] else ""

            if f["is_anomaly"] is True:
                row_style = "red"
            elif f["is_anomaly"] is False and (f["confidence_score"] or 0) >= 80:
                row_style = "green"
            elif f["is_anomaly"] is False:
                row_style = "yellow"
            else:
                row_style = "dim"

            table.add_row(
                f["path"],
                sim,
                conf,
                f["verdict"],
                flags,
                style=row_style,
            )

        console.print(table)
    except ImportError:
        # fallback plain print
        print(json.dumps(report, ensure_ascii=False, indent=2))
