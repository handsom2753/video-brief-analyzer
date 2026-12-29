@echo off
chcp 65001 > nul
echo ============================================
echo  사업 설명회 동영상 분석기 EXE 빌드 스크립트
echo ============================================

pip install -r requirements.txt
pip install pyinstaller

pyinstaller --noconfirm --onefile --windowed ^
  --name "사업설명회_동영상_분석기" ^
  --collect-all rapidocr_onnxruntime ^
  --collect-all faster_whisper ^
  --hidden-import=PySide6 ^
  --hidden-import=google.genai ^
  --hidden-import=cv2 ^
  --hidden-import=pptx ^
  --hidden-import=PIL ^
  main.py

echo.
echo 빌드 완료! dist\사업설명회_동영상_분석기.exe 파일을 확인하세요.
pause
