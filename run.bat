@echo off
cd /d "%~dp0"
if not exist env\Scripts\python.exe (
  echo Run setup.bat first.
  pause
  exit /b 1
)
echo Starting ShinyAudio... (first denoise downloads model weights, please wait)
env\Scripts\python.exe app.py %*
pause
