@echo off
setlocal
cd /d "%~dp0\..\.."
set "PROJECT_PYTHON=%CD%\.venv\Scripts\python.exe"
set "CLIENT_ENTRY="
for /d %%D in ("%CD%\Python*") do if exist "%%~fD\run_desktop_client.py" set "CLIENT_ENTRY=%%~fD\run_desktop_client.py"
if not exist "%PROJECT_PYTHON%" (
  echo [ERROR] Missing project Python 3.13 environment: %PROJECT_PYTHON%
  echo Run: py -3.13 -m venv .venv
  exit /b 1
)
if not defined CLIENT_ENTRY (
  echo [ERROR] Cannot locate run_desktop_client.py
  exit /b 1
)
"%PROJECT_PYTHON%" "%CLIENT_ENTRY%" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo.
  echo [ERROR] Live Clip Agent failed to start. Exit code: %EXIT_CODE%
  pause
)
endlocal
exit /b %EXIT_CODE%
