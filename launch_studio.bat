@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================================================
echo   Lishu-ProtoVoice 1.0 - Evolutionary Vocal Tract Studio (MIT License)
echo ========================================================================
echo.
python -m protovoice ui --port 7870
pause
