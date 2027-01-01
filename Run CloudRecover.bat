@echo off
title CloudRecover
cd /d "%~dp0"
echo Starting CloudRecover. Your browser will open in about 20 seconds.
echo If the page is not ready, wait a little and refresh http://localhost:8501
echo Keep this window open while using the app. Close it to stop.
start "" /min cmd /c "timeout /t 20 /nobreak >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -u -m streamlit run gui\app.py --server.address localhost --server.port 8501 --server.headless true > run_log.txt 2>&1
echo.
echo The app has stopped. Messages from it:
type run_log.txt
pause
