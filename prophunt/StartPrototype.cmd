@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python run_game.py
) else (
  py -3 run_game.py
)
if errorlevel 1 pause
