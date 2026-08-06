from __future__ import annotations
from pathlib import Path
from typing import Optional

from loader import discover_files, load_all
from denoiser import denoise
from vad import run_vad
from embedder import extract_embeddings
from scorer import score_all
from reporter import build_json_report, write_json, write_flagged, print_rich

MODEL_NAME_HQ = "pyannote/embedding + pyannote/speaker-diarization-3.1"
MODEL_NAME_FB = "speechbrain/spkrec-ecapa-voxceleb"


def run(
    input_dir: Optional[str] = None,
    file_list: Optional[str] = None,
    output_dir: Optional[str] = None,
    report_path: str = "report.json",
    threshold: float = 0.75,
    denoise_mode: str = "auto",
    copy_flagged: bool = False,
    include_short: bool = False,
    hf_token: Optional[str] = None,
    use_diarization: bool = False,
) -> int:
    model_name = MODEL_NAME_HQ if hf_token else MODEL_NAME_FB

    # 1. discover & load
    paths = discover_files(input_dir, file_list)
    if not paths:
        print("未找到音频文件。")
        return 3

    print(f"发现 {len(paths)} 个音频文件，开始处理…")
    if use_diarization:
        print("模式：高精度（pyannote 说话人分离 + pyannote/embedding）")
    else:
        print("模式：标准（VAD + ECAPA-TDNN）| 提示：加 --hf-token 启用高精度模式")

    audio_files = load_all(paths)

    embedding_map: dict = {}
    speech_waveforms = []
    valid_keys = []

    for af in audio_files:
        key = str(af.path)
        if af.status == "error":
            embedding_map[key] = {"embedding": None, "is_low_confidence": False, "flags": ["error"]}
            continue

        # 降噪
        if denoise_mode in ("auto", "always"):
            wav, denoised, snr = denoise(af.waveform, af.sample_rate)
        else:
            wav, denoised, snr = af.waveform, False, 0.0

        if use_diarization:
            # 说话人分离：提取主说话人片段
            from diarizer import extract_dominant_speaker
            dia = extract_dominant_speaker(wav, af.sample_rate, hf_token)
            if dia is not None:
                speech_wav = dia.dominant_waveform
                speech_seconds = dia.dominant_speech_seconds
                multi_speaker = dia.num_speakers_detected > 1
                flags = ["multi_speaker_detected"] if multi_speaker else []
            else:
                # 分离失败，回退到 VAD
                vad = run_vad(wav, af.sample_rate)
                if vad.is_silent:
                    embedding_map[key] = {"embedding": None, "is_low_confidence": False, "flags": ["silent"]}
                    continue
                speech_wav = vad.speech_waveform
                speech_seconds = vad.speech_seconds
                flags = ["diarization_fallback_vad"]

            if speech_seconds < 0.5 and not include_short:
                embedding_map[key] = {"embedding": None, "is_low_confidence": False, "flags": ["too_short"]}
                continue

            is_low_conf = speech_seconds < 1.5
            if is_low_conf:
                flags.append("low_confidence")
            speech_waveforms.append(speech_wav)
            valid_keys.append((key, is_low_conf, flags))

        else:
            # 标准 VAD 模式
            vad = run_vad(wav, af.sample_rate)
            if vad.is_silent:
                embedding_map[key] = {"embedding": None, "is_low_confidence": False, "flags": ["silent"]}
                continue
            if vad.is_too_short and not include_short:
                embedding_map[key] = {"embedding": None, "is_low_confidence": False, "flags": ["too_short"]}
                continue
            flags = ["low_confidence"] if vad.is_low_confidence else []
            speech_waveforms.append(vad.speech_waveform)
            valid_keys.append((key, vad.is_low_confidence, flags))

    # 批量提取嵌入
    if speech_waveforms:
        embeddings = extract_embeddings(speech_waveforms, hf_token=hf_token)
        for (key, low_conf, flags), emb in zip(valid_keys, embeddings):
            embedding_map[key] = {
                "embedding": emb,
                "is_low_confidence": low_conf,
                "flags": flags,
            }

    usable_count = sum(1 for v in embedding_map.values() if v["embedding"] is not None)
    if usable_count == 0:
        print("没有可用的语音片段，无法判断。")
        _finalize(embedding_map, audio_files, report_path, output_dir, copy_flagged, threshold, model_name)
        return 2

    result = score_all(embedding_map, threshold)
    report = build_json_report(result, len(paths), model_name, threshold)
    write_json(report, report_path)
    print_rich(report)

    if output_dir:
        write_flagged(result.scores, output_dir, copy=copy_flagged)

    verdict = report["metadata"]["verdict"]
    return 0 if verdict == "CONSISTENT" else (1 if verdict == "INCONSISTENT" else 2)


def _finalize(embedding_map, audio_files, report_path, output_dir, copy_flagged, threshold, model_name):
    result = score_all(embedding_map, threshold)
    report = build_json_report(result, len(audio_files), model_name, threshold)
    write_json(report, report_path)
    print_rich(report)
    if output_dir:
        write_flagged(result.scores, output_dir, copy=copy_flagged)
