@echo off
setlocal
cd /d "%~dp0\..\.."
set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo [ERROR] Project virtual environment was not found: %PYTHON_EXE%
  echo Run the Windows setup script before starting the client.
  exit /b 1
)
"%PYTHON_EXE%" run_desktop_client.py %*
endlocal
