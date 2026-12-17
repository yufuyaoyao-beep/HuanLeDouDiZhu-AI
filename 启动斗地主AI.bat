@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting DouZero AI (http://127.0.0.1:8765) ...
".venv\Scripts\python.exe" web_app.py
pause
