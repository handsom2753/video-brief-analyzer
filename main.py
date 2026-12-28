"""Windows desktop application for analyzing business briefing videos."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from typing import List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from local_analyzer import analyze_video_locally, load_checkpoint
from slide_extractor import (
    ExtractedSlide,
    export_slides_to_pdf,
    export_slides_to_pptx,
    extract_slides_from_video,
    format_timestamp,
)
from video_analyzer import AnalysisResult, analyze_video_with_gemini


class AnalyzeWorker(QThread):
    """Background worker for Gemini or local video transcription and summarization."""

    progress = Signal(int, str)
    finished = Signal(object)
    error = Signal(str)

    def __init__(
        self,
        video_path: str,
        mode: str,
        api_key: str,
        model_name: str,
        whisper_size: str,
        ollama_model: str,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.video_path = video_path
        self.mode = mode
        self.api_key = api_key
        self.model_name = model_name
        self.whisper_size = whisper_size
        self.ollama_model = ollama_model
        self.checkpoint_path = checkpoint_path
        self.cancel_event = threading.Event()

    def request_pause_and_save(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            if self.mode == "local":
                result = analyze_video_locally(
                    video_path=self.video_path,
                    whisper_model_size=self.whisper_size,
                    ollama_model=self.ollama_model,
                    progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                    checkpoint_path=self.checkpoint_path,
                    cancel_event=self.cancel_event,
                )
            else:
                result = analyze_video_with_gemini(
                    video_path=self.video_path,
                    api_key=self.api_key,
                    model_name=self.model_name,
                    progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                )
            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))


class SlideExtractWorker(QThread):
    """Background worker for extracting PPT slide frames from video."""

    progress = Signal(int, str)
    finished = Signal(list)
    error = Signal(str)

    def __init__(self, video_path: str, output_dir: str) -> None:
        super().__init__()
        self.video_path = video_path
        self.output_dir = output_dir

    def run(self) -> None:
        try:
            slides = extract_slides_from_video(
                video_path=self.video_path,
                output_dir=self.output_dir,
                progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
            )
            self.finished.emit(slides)
        except Exception as exc:
            self.error.emit(str(exc))


class MainWindow(QMainWindow):
    """Main Windows application window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("사업 설명회 동영상 분석기 (음성변환 · 요약 · PPT 내보내기)")
        self.resize(1080, 760)

        self.slides: List[ExtractedSlide] = []
        self.slides_temp_dir = tempfile.mkdtemp(prefix="video_slides_")
        self.analyze_worker: Optional[AnalyzeWorker] = None
        self.slide_worker: Optional[SlideExtractWorker] = None

        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(10)
        root_layout.setContentsMargins(14, 14, 14, 14)

        # 1. Input & API Settings
        settings_group = QGroupBox("동영상 및 AI 설정")
        settings_layout = QVBoxLayout(settings_group)

        file_row = QHBoxLayout()
        file_row.addWidget(QLabel("동영상 파일:"))
        self.video_path_edit = QLineEdit()
        self.video_path_edit.setPlaceholderText("분석할 사업 설명회 동영상(.mp4, .mov, .avi 등)을 선택하세요")
        file_row.addWidget(self.video_path_edit, 1)
        browse_btn = QPushButton("찾아보기...")
        browse_btn.clicked.connect(self._browse_video)
        file_row.addWidget(browse_btn)
        settings_layout.addLayout(file_row)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("분석 모드:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Gemini API 모드 (클라우드)", "gemini")
        self.mode_combo.addItem("로컬 무료 모드 (API 키 불필요)", "local")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode_combo, 1)
        settings_layout.addLayout(mode_row)

        self.gemini_widget = QWidget()
        api_row = QHBoxLayout(self.gemini_widget)
        api_row.setContentsMargins(0, 0, 0, 0)
        api_row.addWidget(QLabel("Gemini API Key:"))
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("AIza... (환경변수 GEMINI_API_KEY가 있으면 자동 입력)")
        env_key = os.environ.get("GEMINI_API_KEY", "")
        if env_key:
            self.api_key_edit.setText(env_key)
        api_row.addWidget(self.api_key_edit, 1)

        api_row.addWidget(QLabel("모델:"))
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems(["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-pro"])
        api_row.addWidget(self.model_combo)
        settings_layout.addWidget(self.gemini_widget)

        self.local_widget = QWidget()
        local_row = QHBoxLayout(self.local_widget)
        local_row.setContentsMargins(0, 0, 0, 0)
        local_row.addWidget(QLabel("음성 모델(Whisper):"))
        self.whisper_combo = QComboBox()
        self.whisper_combo.addItems(["base", "small", "medium"])
        local_row.addWidget(self.whisper_combo)

        local_row.addWidget(QLabel("요약 모델(Ollama):"))
        self.ollama_edit = QLineEdit("qwen2.5:7b")
        local_row.addWidget(self.ollama_edit, 1)
        self.local_widget.setVisible(False)
        settings_layout.addWidget(self.local_widget)

        root_layout.addWidget(settings_group)

        # 2. Action Buttons & Progress
        action_row = QHBoxLayout()
        self.analyze_btn = QPushButton("1+2. 말소리 글씨 변환 & 간략/상세 분석")
        self.analyze_btn.setMinimumHeight(38)
        self.analyze_btn.clicked.connect(self._start_analysis)
        action_row.addWidget(self.analyze_btn, 2)

        self.pause_save_btn = QPushButton("현재까지 저장 후 중지")
        self.pause_save_btn.setMinimumHeight(38)
        self.pause_save_btn.setEnabled(False)
        self.pause_save_btn.clicked.connect(self._pause_and_save)
        action_row.addWidget(self.pause_save_btn, 1)

        self.resume_btn = QPushButton("이전 작업 이어하기")
        self.resume_btn.setMinimumHeight(38)
        self.resume_btn.clicked.connect(self._resume_from_checkpoint)
        action_row.addWidget(self.resume_btn, 1)

        self.extract_btn = QPushButton("3. 동영상에서 PPT 화면 추출")
        self.extract_btn.setMinimumHeight(38)
        self.extract_btn.clicked.connect(self._start_slide_extraction)
        action_row.addWidget(self.extract_btn, 1)

        root_layout.addLayout(action_row)

        progress_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        progress_row.addWidget(self.progress_bar, 1)
        self.status_label = QLabel("대기 중")
        self.status_label.setMinimumWidth(260)
        progress_row.addWidget(self.status_label)
        root_layout.addLayout(progress_row)

        # 3. Result Tabs
        self.tabs = QTabWidget()

        self.transcript_edit = self._create_text_tab("전체 스크립트 (말소리 + 화면 내용)", "transcript.txt")
        self.brief_edit = self._create_text_tab("간략 요약", "brief_summary.txt")
        self.detail_edit = self._create_text_tab("상세 분석 정리", "detailed_summary.txt")

        # Tab 4: PPT Slides
        slides_tab = QWidget()
        slides_layout = QVBoxLayout(slides_tab)

        self.slide_list = QListWidget()
        self.slide_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.slide_list.setIconSize(QPixmap(280, 158).size())
        self.slide_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.slide_list.setSpacing(12)
        slides_layout.addWidget(self.slide_list, 1)

        export_row = QHBoxLayout()
        export_pptx_btn = QPushButton("PPTX 파일로 내보내기 (.pptx)")
        export_pptx_btn.clicked.connect(self._export_pptx)
        export_row.addWidget(export_pptx_btn)

        export_pdf_btn = QPushButton("PDF 파일로 내보내기 (.pdf)")
        export_pdf_btn.clicked.connect(self._export_pdf)
        export_row.addWidget(export_pdf_btn)

        open_dir_btn = QPushButton("추출된 이미지 폴더 열기")
        open_dir_btn.clicked.connect(self._open_slides_dir)
        export_row.addWidget(open_dir_btn)

        slides_layout.addLayout(export_row)
        self.tabs.addTab(slides_tab, "추출된 PPT 화면")

        root_layout.addWidget(self.tabs, 1)

    def _create_text_tab(self, title: str, default_filename: str) -> QTextEdit:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        text_edit = QTextEdit()
        text_edit.setReadOnly(False)
        layout.addWidget(text_edit, 1)

        save_btn = QPushButton(f"{title} 파일로 저장...")
        save_btn.clicked.connect(lambda: self._save_text(text_edit.toPlainText(), default_filename))
        layout.addWidget(save_btn, alignment=Qt.AlignmentFlag.AlignRight)

        self.tabs.addTab(tab, title)
        return text_edit

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "동영상 파일 선택",
            "",
            "Video Files (*.mp4 *.mov *.avi *.mkv *.wmv *.webm);;All Files (*.*)",
        )
        if path:
            self.video_path_edit.setText(path)

    def _validate_video_path(self) -> Optional[str]:
        path = self.video_path_edit.text().strip()
        if not path or not os.path.isfile(path):
            QMessageBox.warning(self, "알림", "올바른 동영상 파일을 먼저 선택해 주세요.")
            return None
        return path

    def _on_mode_changed(self) -> None:
        is_local = self.mode_combo.currentData() == "local"
        self.gemini_widget.setVisible(not is_local)
        self.local_widget.setVisible(is_local)

    def _start_analysis(self, checkpoint_path: Optional[str] = None) -> None:
        video_path = self._validate_video_path()
        if not video_path:
            return
        mode = self.mode_combo.currentData()
        api_key = self.api_key_edit.text().strip()
        if mode == "gemini" and not api_key:
            QMessageBox.warning(self, "알림", "Gemini API Key를 입력해 주세요.")
            return

        self.analyze_btn.setEnabled(False)
        self.pause_save_btn.setEnabled(mode == "local")
        self.progress_bar.setValue(0)
        self.status_label.setText("분석 준비 중...")

        self.analyze_worker = AnalyzeWorker(
            video_path=video_path,
            mode=mode,
            api_key=api_key,
            model_name=self.model_combo.currentText(),
            whisper_size=self.whisper_combo.currentText(),
            ollama_model=self.ollama_edit.text().strip() or "qwen2.5:7b",
            checkpoint_path=checkpoint_path if isinstance(checkpoint_path, str) else None,
        )
        self.analyze_worker.progress.connect(self._on_progress)
        self.analyze_worker.finished.connect(self._on_analysis_finished)
        self.analyze_worker.error.connect(self._on_analysis_error)
        self.analyze_worker.start()

    def _pause_and_save(self) -> None:
        if self.analyze_worker and self.analyze_worker.isRunning():
            self.pause_save_btn.setEnabled(False)
            self.status_label.setText("현재까지 내용 저장 후 중지 중...")
            self.analyze_worker.request_pause_and_save()

    def _resume_from_checkpoint(self) -> None:
        ckpt_path, _ = QFileDialog.getOpenFileName(
            self,
            "이어서 진행할 체크포인트 파일 선택",
            "",
            "Checkpoint Files (*.checkpoint.json);;JSON Files (*.json)",
        )
        if not ckpt_path:
            return
        try:
            data = load_checkpoint(ckpt_path)
            video_path = data.get("video_path", "")
            if not video_path or not os.path.isfile(video_path):
                QMessageBox.warning(self, "알림", f"원본 동영상 파일을 찾을 수 없습니다:\n{video_path}")
                return
            self.video_path_edit.setText(video_path)
            local_idx = self.mode_combo.findData("local")
            if local_idx >= 0:
                self.mode_combo.setCurrentIndex(local_idx)
            self._start_analysis(checkpoint_path=ckpt_path)
        except Exception as exc:
            QMessageBox.critical(self, "불러오기 오류", f"체크포인트를 불러올 수 없습니다:\n{exc}")

    def _start_slide_extraction(self) -> None:
        video_path = self._validate_video_path()
        if not video_path:
            return

        self.extract_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("PPT 화면 추출 준비 중...")
        self.slide_list.clear()
        self.slides.clear()

        self.slide_worker = SlideExtractWorker(
            video_path=video_path,
            output_dir=self.slides_temp_dir,
        )
        self.slide_worker.progress.connect(self._on_progress)
        self.slide_worker.finished.connect(self._on_slides_finished)
        self.slide_worker.error.connect(self._on_slides_error)
        self.slide_worker.start()

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_label.setText(msg)

    def _on_analysis_finished(self, result: AnalysisResult) -> None:
        self.analyze_btn.setEnabled(True)
        self.pause_save_btn.setEnabled(False)
        self.transcript_edit.setPlainText(result.transcript)
        self.brief_edit.setPlainText(result.brief_summary)
        self.detail_edit.setPlainText(result.detailed_summary)
        self.tabs.setCurrentIndex(1)
        QMessageBox.information(self, "완료", "음성 변환 및 간략/상세 분석(또는 중간 저장)이 완료되었습니다.")

    def _on_analysis_error(self, err: str) -> None:
        self.analyze_btn.setEnabled(True)
        self.pause_save_btn.setEnabled(False)
        self.status_label.setText("오류 발생")
        QMessageBox.critical(self, "분석 오류", f"오류가 발생했습니다:\n{err}")

    def _on_slides_finished(self, slides: List[ExtractedSlide]) -> None:
        self.extract_btn.setEnabled(True)
        self.slides = slides
        for slide in slides:
            pixmap = QPixmap(slide.image_path).scaled(
                280,
                158,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            item = QListWidgetItem(
                QIcon(pixmap),
                f"슬라이드 {slide.index} ({format_timestamp(slide.timestamp_sec)})",
            )
            self.slide_list.addItem(item)
        self.tabs.setCurrentIndex(3)
        QMessageBox.information(self, "완료", f"총 {len(slides)}장의 PPT 화면을 추출했습니다.")

    def _on_slides_error(self, err: str) -> None:
        self.extract_btn.setEnabled(True)
        self.status_label.setText("오류 발생")
        QMessageBox.critical(self, "추출 오류", f"슬라이드 추출 중 오류가 발생했습니다:\n{err}")

    def _save_text(self, content: str, default_name: str) -> None:
        if not content.strip():
            QMessageBox.information(self, "알림", "저장할 내용이 없습니다.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "텍스트 저장",
            default_name,
            "Text Files (*.txt);;Markdown Files (*.md);;All Files (*.*)",
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            QMessageBox.information(self, "저장 완료", f"저장되었습니다:\n{path}")

    def _export_pptx(self) -> None:
        if not self.slides:
            QMessageBox.warning(self, "알림", "먼저 PPT 화면 추출을 실행해 주세요.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "PPTX로 내보내기",
            "extracted_slides.pptx",
            "PowerPoint (*.pptx)",
        )
        if path:
            export_slides_to_pptx([s.image_path for s in self.slides], path)
            QMessageBox.information(self, "내보내기 완료", f"PPTX 파일이 저장되었습니다:\n{path}")

    def _export_pdf(self) -> None:
        if not self.slides:
            QMessageBox.warning(self, "알림", "먼저 PPT 화면 추출을 실행해 주세요.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "PDF로 내보내기",
            "extracted_slides.pdf",
            "PDF (*.pdf)",
        )
        if path:
            export_slides_to_pdf([s.image_path for s in self.slides], path)
            QMessageBox.information(self, "내보내기 완료", f"PDF 파일이 저장되었습니다:\n{path}")

    def _open_slides_dir(self) -> None:
        if os.path.isdir(self.slides_temp_dir):
            os.startfile(self.slides_temp_dir)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
