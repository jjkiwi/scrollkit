@echo off
rem scrollkit - double-click to start the viewer (http://127.0.0.1:8765/)
setlocal
cd /d "%~dp0"
title scrollkit

rem already running? just open the browser
netstat -ano | findstr /r /c:":8765 .*LISTENING" >nul
if not errorlevel 1 (
    echo scrollkit juz dziala - otwieram przegladarke.
    start "" "http://127.0.0.1:8765/"
    exit /b 0
)

rem first run: create the Python environment
if not exist ".venv\Scripts\scrollkit.exe" (
    echo Pierwsze uruchomienie: instaluje srodowisko Pythona, to potrwa kilka minut...
    if not exist ".venv\Scripts\python.exe" (
        python -m venv .venv || goto :error
    )
    ".venv\Scripts\python.exe" -m pip install -e . || goto :error
)

echo Uruchamiam scrollkit. Zamknij to okno albo nacisnij Ctrl+C, zeby zatrzymac.
".venv\Scripts\scrollkit.exe" serve --cache-gb 20
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Cos poszlo nie tak - przeczytaj komunikat powyzej.
pause
exit /b 1
