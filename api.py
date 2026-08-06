from __future__ import annotations

import os
import shutil
import time
import uuid
from typing import Dict, List, Optional
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator
from contextlib import asynccontextmanager

import asyncio
from concurrent.futures import ProcessPoolExecutor

from cli import LEVEL_PRESETS

HF_TOKEN = os.environ.get("HF_TOKEN")

# 音频本地缓存：处理完不删除，通过 /audio/{task_id}/{filename} 提供给前端试听
# 避免依赖上游签名 URL（会过期 / 跨域 / 特殊字符）
AUDIO_CACHE = Path(os.environ.get("SV_AUDIO_CACHE", "/tmp/sv_audio"))
AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
AUDIO_TTL_SECONDS = int(os.environ.get("SV_AUDIO_TTL", str(6 * 3600)))  # 默认 6 小时

# 进程池：模型推理为 CPU 密集型，用进程池避免阻塞事件循环
_executor: ProcessPoolExecutor | None = None


async def _audio_cleanup_loop():
    """周期清理过期的音频缓存目录。"""
    while True:
        try:
            await asyncio.sleep(3600)
            cutoff = time.time() - AUDIO_TTL_SECONDS
            if not AUDIO_CACHE.exists():
                continue
            for d in AUDIO_CACHE.iterdir():
                try:
                    if d.is_dir() and d.stat().st_mtime < cutoff:
                        shutil.rmtree(d, ignore_errors=True)
                except OSError:
                    pass
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"[audio_cleanup] {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _executor
    _executor = ProcessPoolExecutor(max_workers=1)
    cleanup = asyncio.create_task(_audio_cleanup_loop())
    yield
    cleanup.cancel()
    _executor.shutdown(wait=False)


app = FastAPI(
    title="Speaker Verify API",
    description="声纹一致性检测 — 提交一组音频 URL，异步判断是否来自同一说话人",
    version="1.0.0",
    lifespan=lifespan,
)

# 演示页面
_static_dir = Path(__file__).parent / "static"
if _static_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(_static_dir), html=True), name="static")

# 本地音频代理：避免依赖签名 URL（会过期 / 跨域 / 特殊字符）
app.mount("/audio", StaticFiles(directory=str(AUDIO_CACHE)), name="audio")

# 内存任务存储（生产环境替换为 Redis）
_tasks: Dict[str, dict] = {}


class SubmitRequest(BaseModel):
    group_id: str = "default"
    audio_urls: List[str]
    level: int = 1
    threshold: Optional[float] = None

    @field_validator("audio_urls")
    @classmethod
    def check_urls(cls, v):
        if not v:
            raise ValueError("audio_urls 不能为空")
        if len(v) > 500:
            raise ValueError("单次最多提交 500 条音频")
        return v

    @field_validator("level")
    @classmethod
    def check_level(cls, v):
        if v not in LEVEL_PRESETS:
            raise ValueError(f"level 须为 {sorted(LEVEL_PRESETS)} 之一")
        return v


class TaskStatus(BaseModel):
    task_id: str
    group_id: str
    status: str          # pending | running | done | failed
    total: int
    processed: int
    result: Optional[dict] = None
    error: Optional[str] = None


def _download_audio(url: str, dest_dir: str) -> tuple[str, str]:
    """下载单条音频到临时目录，返回 (url, 本地路径)。"""
    suffix = Path(url.split("?")[0]).suffix or ".mp3"
    local = os.path.join(dest_dir, uuid.uuid4().hex + suffix)
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        r = client.get(url)
        r.raise_for_status()
    with open(local, "wb") as f:
        f.write(r.content)
    return url, local


def _run_pipeline_sync(local_paths: List[str], hf_token: Optional[str],
                        level: int, threshold: Optional[float],
                        url_map: Optional[dict] = None) -> dict:
    """在子进程中执行 pipeline，返回 JSON report dict。"""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))

    from loader import load_all
    from denoiser import denoise
    from vad import run_vad
    from embedder import extract_embeddings
    from scorer import score_all
    from reporter import build_json_report

    preset = LEVEL_PRESETS[level]
    model_key = "threshold_pyannote" if hf_token else "threshold_ecapa"
    final_threshold = threshold if threshold is not None else preset[model_key]
    denoise_mode = preset["denoise_mode"]
    model_name = "pyannote/embedding" if hf_token else "speechbrain/spkrec-ecapa-voxceleb"

    paths = [Path(p) for p in local_paths]
    audio_files = load_all(paths)

    embedding_map: dict = {}
    speech_waveforms = []
    valid_keys = []

    for af in audio_files:
        key = str(af.path)
        if af.status == "error":
            embedding_map[key] = {"embedding": None, "is_low_confidence": False, "flags": ["error"]}
            continue

        wav, denoised, snr = denoise(af.waveform, af.sample_rate) if denoise_mode in ("auto", "always") \
            else (af.waveform, False, 0.0)

        vad = run_vad(wav, af.sample_rate)
        if vad.is_silent:
            embedding_map[key] = {"embedding": None, "is_low_confidence": False, "flags": ["silent"]}
            continue
        if vad.is_too_short:
            embedding_map[key] = {"embedding": None, "is_low_confidence": False, "flags": ["too_short"]}
            continue

        flags = ["low_confidence"] if vad.is_low_confidence else []
        speech_waveforms.append(vad.speech_waveform)
        valid_keys.append((key, vad.is_low_confidence, flags))

    # 分批提取嵌入（每批 50 条），避免大批量时内存峰值过高
    BATCH = 50
    all_embeddings = []
    for i in range(0, len(speech_waveforms), BATCH):
        batch_wavs = speech_waveforms[i:i + BATCH]
        all_embeddings.extend(extract_embeddings(batch_wavs, hf_token=hf_token))

    for (key, low_conf, flags), emb in zip(valid_keys, all_embeddings):
        embedding_map[key] = {"embedding": emb, "is_low_confidence": low_conf, "flags": flags}

    result = score_all(embedding_map, final_threshold)
    report = build_json_report(result, len(paths), model_name, final_threshold)

    # 把临时本地路径替换为本地服务 URL
    for f in report.get("files", []):
        local = f.get("path", "")
        if url_map:
            f["url"] = url_map.get(local, local)
        f.pop("path", None)

    anomalous = [f for f in report.get("files", []) if f.get("is_anomaly")]
    report["anomalous_urls"] = [f["url"] for f in anomalous]
    report["anomalous_details"] = [
        {
            "url": f["url"],
            "similarity": round(f.get("similarity_to_centroid", 0), 4),
            "confidence": round(f.get("confidence_score", 0), 1),
            "flags": f.get("flags", []),
        }
        for f in anomalous
    ]
    return report


async def _process_task(task_id: str, group_id: str, audio_urls: List[str],
                         level: int, threshold: Optional[float]):
    """后台协程：下载 → 推理 → 更新任务状态。音频文件保留供前端试听。"""
    _tasks[task_id]["status"] = "running"
    audio_dir = AUDIO_CACHE / task_id
    audio_dir.mkdir(parents=True, exist_ok=True)

    try:
        sem = asyncio.Semaphore(10)
        expired_count = 0

        async def _dl(url):
            nonlocal expired_count
            async with sem:
                loop = asyncio.get_event_loop()
                try:
                    return await loop.run_in_executor(None, _download_audio, url, str(audio_dir))
                except Exception as e:
                    err_str = str(e)
                    if "403" in err_str or "404" in err_str or "forbidden" in err_str.lower():
                        expired_count += 1
                    print(f"[跳过] 下载失败 {url[:80]}… : {e}")
                    return None

        results = await asyncio.gather(*[_dl(u) for u in audio_urls])
        pairs = [p for p in results if p is not None]
        # url_map：本地路径 -> 同源服务 URL（前端用这个，永不过期）
        url_map = {local: f"/audio/{task_id}/{Path(local).name}" for _, local in pairs}
        local_paths = list(url_map.keys())
        _tasks[task_id]["processed"] = len(local_paths)

        if not local_paths:
            reason = "音频链接已失效" if expired_count > 0 else "全部音频下载失败"
            _tasks[task_id].update({"status": "failed", "error": reason})
            shutil.rmtree(audio_dir, ignore_errors=True)
            return

        loop = asyncio.get_event_loop()
        report = await loop.run_in_executor(
            _executor, _run_pipeline_sync, local_paths, HF_TOKEN, level, threshold, url_map
        )

        # INDETERMINATE 通常是有效音频太少（< 2 条），无法构建声纹基准
        meta = report.get("metadata") or {}
        if meta.get("verdict") == "INDETERMINATE":
            usable = meta.get("usable_files", 0)
            _tasks[task_id].update({
                "status": "failed",
                "error": f"有效音频不足（{usable} 条），无法构建声纹基准",
                "result": report,
            })
        else:
            _tasks[task_id].update({"status": "done", "result": report})

    except Exception as e:
        _tasks[task_id].update({"status": "failed", "error": str(e)})
        shutil.rmtree(audio_dir, ignore_errors=True)
    # 成功的任务保留音频，由 _audio_cleanup_loop 按 TTL 清理


@app.post("/tasks", response_model=TaskStatus, status_code=202)
async def submit_task(req: SubmitRequest):
    """
    提交检测任务。

    - **group_id**：任意字符串，用于标识这批音频属于同一个人/同一组（仅展示用，不参与判定）
    - **audio_urls**：音频公网 URL 列表（最多 500 条）
    - **level**：检测严格度 1（宽松）/ 2（标准）/ 3（严格，需要 HF_TOKEN）
    - **threshold**：手动覆盖余弦相似度阈值，优先于 level 默认值

    返回 task_id，通过 GET /tasks/{task_id} 轮询结果。
    """
    task_id = uuid.uuid4().hex
    _tasks[task_id] = {
        "task_id": task_id,
        "group_id": req.group_id,
        "status": "pending",
        "total": len(req.audio_urls),
        "processed": 0,
        "result": None,
        "error": None,
    }
    asyncio.create_task(_process_task(task_id, req.group_id, req.audio_urls, req.level, req.threshold))
    return _tasks[task_id]


@app.get("/tasks/{task_id}", response_model=TaskStatus)
async def get_task(task_id: str):
    """查询任务状态与结果。"""
    task = _tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="task not found")
    return task


@app.get("/health")
async def health():
    return {"status": "ok", "hf_token_loaded": bool(HF_TOKEN)}
