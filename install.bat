@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=py -3.12"
%PY% -c "import sys" >nul 2>&1
if errorlevel 1 set "PY=python"
%PY% -c "import sys,struct;sys.exit(not (sys.version_info[:2]==(3,12) and struct.calcsize('P')==8))"
if errorlevel 1 goto version
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if errorlevel 1 goto fail
set "EXEC=.venv\Scripts\python.exe"
"%EXEC%" -c "import sys,struct;sys.exit(not (sys.version_info[:2]==(3,12) and struct.calcsize('P')==8))"
if errorlevel 1 goto version
"%EXEC%" -m pip install --upgrade pip
if errorlevel 1 goto fail
"%EXEC%" -m pip install -r requirements-render.txt
if errorlevel 1 goto fail
"%EXEC%" -m pip check
if errorlevel 1 goto fail
"%EXEC%" -c "from app import app"
if errorlevel 1 goto fail
echo Готово. Запустите start.bat.
pause
exit /b 0
:version
echo Установите Python 3.12 x64 с добавлением в PATH. При старой .venv распакуйте комплект в новую папку.
pause
exit /b 1
:fail
echo Ошибка установки. Проверьте доступ к интернету, версию Python и права на запись в папку.
pause
exit /b 1
