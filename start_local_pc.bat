@echo off
setlocal

rem Starts the LOCAL PC side of the Hybrid Colab architecture:
rem   - Milvus Lite (:19530)
rem   - FastAPI backend (:8000) WITH /internal/worker/* bridge for Colab
rem   - Vite frontend (:5173)
rem Does NOT start a local GPU worker (Google Colab handles GPU jobs).

set "ROOT=%~dp0"

if not exist "%ROOT%.venv\Scripts\python.exe" (
  echo Python venv not found at "%ROOT%.venv". Run setup steps in COLAB_SETUP.md first.
  pause
  exit /b 1
)

if exist "%ROOT%.env" (
  for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%ROOT%.env") do set "%%A=%%B"
)

if not defined ATMCCTV_SECRET (
  for /f %%S in ('powershell -NoProfile -Command "$b = New-Object byte[] 32; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b); [BitConverter]::ToString($b).Replace('-','')"') do (
    set "ATMCCTV_SECRET=%%S"
    >>"%ROOT%.env" echo(
    >>"%ROOT%.env" echo ATMCCTV_SECRET=%%S
  )
)

if not defined WORKER_SECRET (
  for /f %%S in ('powershell -NoProfile -Command "$b = New-Object byte[] 32; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b); [BitConverter]::ToString($b).Replace('-','')"') do (
    set "WORKER_SECRET=%%S"
    >>"%ROOT%.env" echo WORKER_SECRET=%%S
  )
  echo Generated WORKER_SECRET and saved it to .env
)

echo.
echo Copy this WORKER_SECRET into your Google Colab notebook (Cell 3 / Colab Secrets):
echo   %WORKER_SECRET%
echo.

netstat -ano | findstr ":19530 " | findstr "LISTENING" >nul 2>nul
if errorlevel 1 (
  start "ATMCCTV Milvus" /D "%ROOT%." cmd /k .venv\Scripts\milvus-lite.exe server --data-dir data\milvus --port 19530
  timeout /t 3 /nobreak >nul
) else (
  echo Milvus Lite already listening on port 19530, reusing existing instance.
)

start "ATMCCTV API (Bridge Enabled)" /D "%ROOT%." cmd /k .venv\Scripts\python.exe -m uvicorn atmcctv.api.main:app --host 127.0.0.1 --port 8000
timeout /t 2 /nobreak >nul
start "ATMCCTV Frontend" /D "%ROOT%frontend" cmd /k npm run dev

echo.
echo PC services started (no local GPU worker).
echo Next: expose port 8000 with cloudflared:
echo   cloudflared tunnel --url http://127.0.0.1:8000
echo.
endlocal
