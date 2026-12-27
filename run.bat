@echo off
setlocal
if not defined COMFYUI_PORTABLE set "COMFYUI_PORTABLE=C:\AI\ComfyUI_windows_portable"
set "PYTHON=%COMFYUI_PORTABLE%\python_embeded\python.exe"
if not exist "%PYTHON%" (
  echo Python was not found at "%PYTHON%".
  echo Set COMFYUI_PORTABLE to your ComfyUI portable folder.
  pause
  exit /b 1
)
pushd "%~dp0" || exit /b 1
"%PYTHON%" -B "%~dp0auto_color.py" %*
set "EXIT_CODE=%errorlevel%"
popd
pause
exit /b %EXIT_CODE%
