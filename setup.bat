@echo off
setlocal
cd /d "%~dp0"
echo ============================================
echo   ShinyAudio setup (one time)
echo ============================================

where uv >nul 2>nul
if errorlevel 1 (
  echo [1/4] Installing uv (fast Python + package manager from astral.sh^)...
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
) else (
  echo [1/4] uv found.
)

echo [2/4] Creating Python 3.11 environment in .\env ...
if not exist env (
  uv venv env --python 3.11 || goto :fail
)

echo [3/4] Installing PyTorch...
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo   No NVIDIA GPU detected - installing CPU build.
  uv pip install --python env\Scripts\python.exe torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cpu || goto :fail
) else (
  echo   NVIDIA GPU detected - installing CUDA build.
  uv pip install --python env\Scripts\python.exe torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail
)

echo [4/4] Installing app packages...
uv pip install --python env\Scripts\python.exe -r requirements.txt || goto :fail

env\Scripts\python.exe -c "import torch; print('  torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo.
  echo NOTE: ffmpeg not found. WAV/FLAC/MP3 still work, but for M4A or video
  echo       files install it with:  winget install Gyan.FFmpeg
)

echo.
echo Setup complete. Double-click run.bat to start ShinyAudio.
pause
exit /b 0

:fail
echo.
echo Setup FAILED - scroll up to see the error.
pause
exit /b 1
