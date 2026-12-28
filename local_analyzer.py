"""Local offline video transcription, OCR screen reading, and Ollama summarization."""

from __future__ import annotations

import json
import shutil
import tempfile
from typing import Callable, List, Optional

import requests
from faster_whisper import WhisperModel
from rapidocr_onnxruntime import RapidOCR

from slide_extractor import extract_slides_from_video, format_timestamp
from video_analyzer import AnalysisResult


def _extract_slide_texts(
    video_path: str,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> List[str]:
    """Extract slide frames and run RapidOCR to read on-screen text."""
    temp_dir = tempfile.mkdtemp(prefix="local_ocr_slides_")
    try:
        slides = extract_slides_from_video(
            video_path=video_path,
            output_dir=temp_dir,
            sample_interval_sec=2.0,
            progress_callback=lambda pct, msg: (
                progress_callback(int(pct * 0.25), f"화면 슬라이드 분석 중... ({msg})")
                if progress_callback
                else None
            ),
        )
        ocr = RapidOCR()
        slide_notes: List[str] = []
        for idx, slide in enumerate(slides):
            result, _ = ocr(slide.image_path)
            lines = [item[1] for item in result] if result else []
            text_block = " / ".join(lines).strip()
            if text_block:
                ts = format_timestamp(slide.timestamp_sec)
                slide_notes.append(f"[{ts} 화면 {slide.index}] {text_block}")
            if progress_callback and slides:
                pct = 25 + int(((idx + 1) / len(slides)) * 15)
                progress_callback(pct, f"화면 글자 인식(OCR) 중... ({idx + 1}/{len(slides)})")
        return slide_notes
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _summarize_with_ollama(
    combined_text: str,
    ollama_model: str,
    ollama_url: str,
) -> tuple[str, str]:
    """Generate brief and detailed summaries using a local Ollama server."""
    prompt = f"""다음은 사업 설명회 동영상에서 추출한 발표자 음성 스크립트와 화면(PPT) 텍스트입니다.
이를 바탕으로 아래 JSON 형식으로만 한국어 요약을 작성하세요.

{{
  "brief_summary": "한 줄 핵심 주제 + 핵심 요약 3~5개 불릿 + 주요 키워드",
  "detailed_summary": "1. 발표 개요\\n2. 섹션별 상세 내용(화면 수치 포함)\\n3. 핵심 강점 및 기대효과\\n4. 결론"
}}

[추출된 내용]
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


def analyze_video_locally(
    video_path: str,
    whisper_model_size: str = "base",
    ollama_model: str = "qwen2.5:7b",
    ollama_url: str = "http://localhost:11434",
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> AnalysisResult:
    """Analyze video completely offline using faster-whisper, RapidOCR, and Ollama."""
    if progress_callback:
        progress_callback(5, "로컬 분석 준비 중...")

    # 1. Screen OCR
    slide_notes = _extract_slide_texts(video_path, progress_callback=progress_callback)

    # 2. Speech-to-Text with faster-whisper
    if progress_callback:
        progress_callback(45, f"로컬 음성 인식 모델({whisper_model_size}) 로딩 중...")

    model = WhisperModel(whisper_model_size, device="auto", compute_type="auto")

    if progress_callback:
        progress_callback(55, "말소리를 글씨로 변환 중 (로컬 STT)...")

    segments, _ = model.transcribe(video_path, language="ko", vad_filter=True)
    transcript_lines: List[str] = []
    for seg in segments:
        ts = format_timestamp(seg.start)
        text = seg.text.strip()
        if text:
            transcript_lines.append(f"[{ts}] {text}")

    full_transcript = "\n".join(transcript_lines)
    if slide_notes:
        full_transcript += "\n\n=== [동영상 화면(PPT) 추출 텍스트] ===\n" + "\n".join(slide_notes)

    # 3. Local LLM Summarization via Ollama
    if progress_callback:
        progress_callback(80, f"로컬 AI({ollama_model})로 간략/상세 요약 생성 중...")

    try:
        brief, detailed = _summarize_with_ollama(
            combined_text=full_transcript,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
        )
    except Exception as exc:
        notice = (
            f"[Ollama 요약 생성 실패: {exc}]\n\n"
            "※ 로컬 요약을 사용하려면 PC에 Ollama(https://ollama.com)를 설치한 뒤 "
            f"터미널에서 'ollama run {ollama_model}'을 먼저 실행해 주세요.\n"
            "※ 음성 변환 및 화면 텍스트 추출 결과는 '전체 스크립트' 탭에서 바로 확인하실 수 있습니다."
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
