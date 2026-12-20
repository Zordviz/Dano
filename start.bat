@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" goto missing
call ".venv\Scripts\activate.bat"
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto failed
exit /b 0
:missing
echo Сначала запустите install.bat.
pause
exit /b 1
:failed
echo Приложение остановлено с ошибкой. Проверьте сообщения выше и доступность порта 8765.
pause
exit /b 1
