@echo off
setlocal
cd /d "%~dp0" || exit /b 1

set "PYTHON=F:\GameSkill\.venv-gamescaling\Scripts\python.exe"
set "FFMPEG=C:\Users\Yang\AppData\Local\Programs\ffmpeg\bin\ffmpeg.exe"
set "TEACHER=%~dp0src\yolo_rule_teacher.py"
if defined FRAMEPILOT_RUNS_DIR (set "RECORD_ROOT=%FRAMEPILOT_RUNS_DIR%") else (set "RECORD_ROOT=%TEMP%\FramePilot\yolo-rule-runs")

if not exist "%PYTHON%" (
    echo Python environment not found: "%PYTHON%"
    pause
    exit /b 1
)
if not exist "%TEACHER%" (
    echo YOLO teacher script not found: "%TEACHER%"
    pause
    exit /b 1
)

:new_run_id
set "RUN_ID=%RANDOM%-%RANDOM%-%RANDOM%"
set "RECORD_DIR=%RECORD_ROOT%\%RUN_ID%"
if exist "%RECORD_DIR%" goto new_run_id

echo Use only in the official practice range.
echo Set 1 respawning bot, focus the game, then tap F8. It picks the nearest target.
echo If no target is within 80px, it retries 640 at lower confidence, then uses 960 if needed.
echo Low-confidence targets need two matching frames; it rechecks after moving and fires within 10px.
echo After 3 missing frames it searches, then exits if none are found.
echo Hold F12 or switch focus to stop immediately.
"%PYTHON%" "%TEACHER%" --duration 60 --confidence-threshold 0.1 --nms-iou-threshold 0.5 --record-dir "%RECORD_DIR%" --execute --practice-range --fire-until-lost --port COM4 --aim-point body
set "EXIT_CODE=%ERRORLEVEL%"

if exist "%RECORD_DIR%\000000.jpg" (
    if exist "%FFMPEG%" (
        "%FFMPEG%" -hide_banner -loglevel warning -y -framerate 10 -start_number 0 -i "%RECORD_DIR%\%%06d.jpg" -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p "%RECORD_DIR%\gameplay.mp4"
    ) else (
        echo FFmpeg not found; JPEG frames and trace remain available.
    )
)
echo Run artifacts: "%RECORD_DIR%"
pause
exit /b %EXIT_CODE%
