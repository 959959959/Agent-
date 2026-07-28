@echo off
setlocal
cd /d "%~dp0\..\.."
python run_desktop_client.py %*
endlocal
