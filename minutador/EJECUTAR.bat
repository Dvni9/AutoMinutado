@echo off
cd /d "%~dp0"
call venv\Scripts\activate
python minutador.py
pause
