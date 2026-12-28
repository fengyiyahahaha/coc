@echo off
setlocal
chcp 65001 >nul
"%~dp0engine\python.exe" -I -B -X utf8 "%~dp0app\tools\skin_review.py" "%~1"
if errorlevel 1 pause
endlocal
