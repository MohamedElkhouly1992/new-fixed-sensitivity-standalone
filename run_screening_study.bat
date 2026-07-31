@echo off
setlocal enabledelayedexpansion
cd /d %~dp0
for /f "delims=" %%i in ('python sensitivity_runner.py init --config configs\study_config_screening.json') do set STUDY=%%i
echo Study: !STUDY!
python sensitivity_supervisor.py --study "!STUDY!" --workers 1 --batch-size 3
pause
