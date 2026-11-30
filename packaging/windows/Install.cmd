@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 goto failed
echo Installation complete. Run Start.cmd to open the app.
pause
exit /b 0
:failed
echo Installation failed. Install 64-bit Python 3.12 with the Python Launcher and check your network connection.
pause
exit /b 1
