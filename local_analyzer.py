"""Local offline video transcription and Ollama summarization
with fast checkpoint save & resume support.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Callable, Dict, List, Optional

import requests
from faster_whisper import WhisperModel

from slide_extractor import format_timestamp
from video_analyzer import AnalysisResult


def get_default_checkpoint_path(video_path: str) -> str:
    """Return default checkpoint JSON path next to the video file."""
    return f"{video_path}.checkpoint.json"


def save_checkpoint(checkpoint_path: str, data: Dict[str, Any]) -> None:
    """Save analysis progress to a JSON checkpoint file."""
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    """Load analysis progress from a JSON checkpoint file."""
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _summarize_with_ollama(
    combined_text: str,
    ollama_model: str,
    ollama_url: str,
) -> tuple[str, str]:
    """Generate brief and detailed summaries using a local Ollama server."""
    prompt = f"""다음은 사업 설명회 동영상에서 추출한 발표자 음성 스크립트입니다.
이를 바탕으로 아래 JSON 형식으로만 한국어 요약을 작성하세요.

{{
  "brief_summary": "한 줄 핵심 주제 + 핵심 요약 3~5개 불릿 + 주요 키워드",
  "detailed_summary": "1. 발표 개요\\n2. 섹션별 상세 내용\\n3. 핵심 강점 및 기대효과\\n4. 결론"
}}

[스크립트 내용]
{combined_text[:12000]}
"""
    resp = requests.post(
        f"{ollama_url.rstrip('/')}/api/generate",
        json={
            "model": ollama_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        },
        timeout=300,
    )
    resp.raise_for_status()
    raw = resp.json().get("response", "{}").strip()
    data = json.loads(raw)
    return data.get("brief_summary", ""), data.get("detailed_summary", "")


def _build_transcript_text(segments: List[Dict[str, Any]]) -> str:
    lines = [f"[{format_timestamp(s['start'])}] {s['text']}" for s in segments if s.get("text")]
    return "\n".join(lines)


def analyze_video_locally(
    video_path: str,
    whisper_model_size: str = "base",
    ollama_model: str = "qwen2.5:7b",
    ollama_url: str = "http://localhost:11434",
    progress_callback: Optional[Callable[[int, str], None]] = None,
    checkpoint_path: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> AnalysisResult:
    """Analyze video offline with checkpoint save/resume support (no slow OCR)."""
    ckpt_path = checkpoint_path or get_default_checkpoint_path(video_path)

    state: Dict[str, Any] = {
        "video_path": video_path,
        "segments": [],
        "last_processed_sec": 0.0,
        "completed": False,
    }

    if os.path.isfile(ckpt_path):
        try:
            loaded = load_checkpoint(ckpt_path)
            # Normalize paths for comparison on Windows
            loaded_vid = os.path.normpath(loaded.get("video_path", ""))
            curr_vid = os.path.normpath(video_path)
            if loaded_vid == curr_vid:
                state.update(loaded)
                if progress_callback:
                    ts = format_timestamp(state.get("last_processed_sec", 0.0))
                    progress_callback(10, f"이전 작업 불러옴 ({ts} 지점부터 이어서 진행)")
        except Exception:
            pass
    else:
        save_checkpoint(ckpt_path, state)

    if cancel_event and cancel_event.is_set():
        save_checkpoint(ckpt_path, state)
        partial = _build_transcript_text(state["segments"])
        return AnalysisResult(transcript=partial, brief_summary="[중간 저장됨]", detailed_summary="[중간 저장됨]")

    if progress_callback:
        progress_callback(20, f"로컬 음성 인식 모델({whisper_model_size}) 로딩 중...")

    model = WhisperModel(whisper_model_size, device="auto", compute_type="auto")

    if cancel_event and cancel_event.is_set():
        save_checkpoint(ckpt_path, state)
        partial = _build_transcript_text(state["segments"])
        return AnalysisResult(transcript=partial, brief_summary="[중간 저장됨]", detailed_summary="[중간 저장됨]")

    resume_sec = float(state.get("last_processed_sec", 0.0))

    if progress_callback:
        if resume_sec > 0:
            progress_callback(30, f"{format_timestamp(resume_sec)} 지점부터 이어서 음성 변환 중...")
        else:
            progress_callback(30, "말소리를 글씨로 변환 중 (로컬 STT)...")

    # Disable vad_filter and condition_on_previous_text to prevent hangs on long/silent sections
    segments_iter, _ = model.transcribe(
        video_path,
        language="ko",
        vad_filter=False,
        condition_on_previous_text=False,
    )

    for seg in segments_iter:
        if cancel_event and cancel_event.is_set():
            save_checkpoint(ckpt_path, state)
            partial = _build_transcript_text(state["segments"])
            ts = format_timestamp(state["last_processed_sec"])
            msg = (
                f"[중간 저장 완료: {ts}까지 분석됨]\n"
                f"저장 위치: {ckpt_path}\n\n"
                "다음에 앱을 켜고 '이전 작업 이어하기'를 누르면 이 지점부터 계속 진행됩니다."
            )
            return AnalysisResult(transcript=partial, brief_summary=msg, detailed_summary=msg)

        # Skip already-processed segments when resuming
        if seg.end <= resume_sec + 0.1:
            if progress_callback:
                progress_callback(35, f"이전 구간 건너뛰는 중... ({format_timestamp(seg.end)} / {format_timestamp(resume_sec)})")
            continue

        text = seg.text.strip()
        if text:
            state["segments"].append({"start": float(seg.start), "end": float(seg.end), "text": text})
            state["last_processed_sec"] = float(seg.end)
            if len(state["segments"]) % 5 == 0:
                save_checkpoint(ckpt_path, state)
            if progress_callback:
                progress_callback(60, f"음성 변환 중... ({format_timestamp(seg.end)} 완료)")

    save_checkpoint(ckpt_path, state)
    full_transcript = _build_transcript_text(state["segments"])

    # Local LLM Summarization via Ollama
    if progress_callback:
        progress_callback(85, f"로컬 AI({ollama_model})로 간략/상세 요약 생성 중...")

    try:
        brief, detailed = _summarize_with_ollama(
            combined_text=full_transcript,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
        )
        state["completed"] = True
        save_checkpoint(ckpt_path, state)
    except Exception as exc:
        notice = (
            f"[Ollama 요약 생성 실패: {exc}]\n\n"
            "※ 로컬 요약을 사용하려면 PC에 Ollama(https://ollama.com)를 설치한 뒤 "
            f"터미널에서 'ollama run {ollama_model}'을 먼저 실행해 주세요.\n"
            "※ 음성 변환 결과는 '전체 스크립트' 탭에서 바로 확인하실 수 있습니다."
        )
        brief = notice
        detailed = notice

    if progress_callback:
        progress_callback(100, "로컬 무료 분석 완료!")

    return AnalysisResult(
        transcript=full_transcript,
        brief_summary=brief,
        detailed_summary=detailed,
    )
