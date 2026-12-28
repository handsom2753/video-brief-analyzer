"""Gemini-powered video transcription, screen-aware analysis, and summarization."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Callable, Optional

from google import genai
from google.genai import types


@dataclass
class AnalysisResult:
    """Structured result from Gemini video analysis."""

    transcript: str
    brief_summary: str
    detailed_summary: str


ANALYSIS_PROMPT = """당신은 사업 설명회 및 프레젠테이션 동영상 전문 분석가입니다.
첨부된 동영상을 처음부터 끝까지 시청하고, **발표자의 말소리(음성)**와 **동영상 화면에 나오는 PPT/자료 내용(제목, 텍스트, 도표, 수치 등)**을 모두 종합하여 다음 3가지를 한국어로 작성하세요.

반드시 아래 JSON 형식으로만 응답하세요:
{
  "transcript": "전체 스크립트 (아래 규칙 준수)",
  "brief_summary": "간략 요약 (아래 규칙 준수)",
  "detailed_summary": "상세 분석 정리 (아래 규칙 준수)"
}

[작성 규칙]
1. transcript (말소리 글씨 변환 + 화면 내용 반영):
   - 발표자의 말소리를 빠짐없이 자연스러운 한국어 문장으로 받아쓰세요.
   - 중요한 구간마다 [MM:SS] 타임스탬프를 표시하세요.
   - 화면에 새로운 PPT 슬라이드나 중요 도표/수치가 나오면, 괄호나 구분선으로 `[화면: 슬라이드 제목 또는 핵심 수치/내용]`을 함께 적어 말소리와 화면 내용이 연결되도록 작성하세요.

2. brief_summary (간략 내용):
   - 바쁜 의사결정자가 30초 만에 파악할 수 있도록 작성하세요.
   - 구성:
     * 한 줄 핵심 주제
     * 핵심 요약 (3~5개 불릿 포인트)
     * 주요 키워드 및 핵심 수치

3. detailed_summary (상세 내용):
   - 동영상 화면 내용과 발표자 설명을 결합해 체계적인 보고서 형태로 작성하세요.
   - 구성:
     * 1. 발표 개요 및 목적
     * 2. 섹션/주제별 상세 내용 (화면의 표/그래프/수치 근거 포함)
     * 3. 핵심 강점 및 기대 효과
     * 4. 결론 및 시사점
"""


def analyze_video_with_gemini(
    video_path: str,
    api_key: str,
    model_name: str = "gemini-3.5-flash-lite",
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> AnalysisResult:
    """Upload a video to Gemini, transcribe speech + screen content, and summarize.

    Args:
        video_path: Local path to the video file.
        api_key: Gemini API key.
        model_name: Gemini model ID (default: gemini-2.5-flash).
        progress_callback: Optional callback receiving (percent, message).

    Returns:
        AnalysisResult containing transcript, brief_summary, and detailed_summary.
    """
    if not api_key.strip():
        raise ValueError("Gemini API 키를 입력해 주세요.")

    max_bytes = 2 * 1024 * 1024 * 1024  # 2GB Gemini File API limit
    file_size = os.path.getsize(video_path)
    if file_size >= max_bytes:
        size_gb = file_size / (1024 ** 3)
        raise ValueError(
            f"동영상 용량({size_gb:.2f} GB)이 Gemini API 최대 제한(2.00 GB)을 초과했습니다.\n\n"
            "해결 방법:\n"
            "1. 상단 '분석 모드'에서 [로컬 무료 모드]를 선택해 분석하세요 (용량 제한 없음).\n"
            "2. 또는 동영상을 2GB 이하로 분할/압축한 뒤 다시 시도해 주세요."
        )

    client = genai.Client(api_key=api_key.strip())

    if progress_callback:
        progress_callback(10, "동영상을 Gemini 서버에 업로드 중...")

    # Copy to a temporary ASCII-only filename to avoid X-Goog-Upload-File-Name header encoding errors
    ext = os.path.splitext(video_path)[1] or ".mp4"
    temp_dir = tempfile.mkdtemp(prefix="gemini_upload_")
    ascii_video_path = os.path.join(temp_dir, f"upload_video{ext}")
    shutil.copy2(video_path, ascii_video_path)

    uploaded_file = None
    try:
        uploaded_file = client.files.upload(file=ascii_video_path)
        # Wait for Gemini to finish processing the video file
        while uploaded_file.state and uploaded_file.state.name == "PROCESSING":
            if progress_callback:
                progress_callback(30, "동영상 인코딩 및 처리 대기 중...")
            time.sleep(3)
            uploaded_file = client.files.get(name=uploaded_file.name)

        if uploaded_file.state and uploaded_file.state.name == "FAILED":
            raise RuntimeError("Gemini 서버에서 동영상 처리에 실패했습니다.")

        if progress_callback:
            progress_callback(55, "음성 및 화면 내용 분석 중 (간략/상세 요약 생성)...")

        response = client.models.generate_content(
            model=model_name,
            contents=[uploaded_file, ANALYSIS_PROMPT],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )

        if progress_callback:
            progress_callback(90, "분석 결과 정리 중...")

        raw_text = (response.text or "").strip()
        data = json.loads(raw_text)

        result = AnalysisResult(
            transcript=data.get("transcript", ""),
            brief_summary=data.get("brief_summary", ""),
            detailed_summary=data.get("detailed_summary", ""),
        )

        if progress_callback:
            progress_callback(100, "음성 변환 및 내용 분석 완료!")

        return result
    finally:
        # Clean up uploaded file from Gemini storage and local temp copy
        try:
            if uploaded_file and uploaded_file.name:
                client.files.delete(name=uploaded_file.name)
        except Exception:
            pass
        shutil.rmtree(temp_dir, ignore_errors=True)
