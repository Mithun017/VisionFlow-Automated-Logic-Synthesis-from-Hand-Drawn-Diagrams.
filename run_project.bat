@echo off
setlocal

echo.
echo ============================================================
echo   🧠 VISIONFLOW: MULTIMODAL LOGIC BRIDGE STARTUP
echo ============================================================
echo.

:: Get the current directory to use as absolute path for new windows
set PROJECT_DIR=%~dp0

echo [+] Cleaning up existing processes on ports 8001 and 3001 (if any)...
powershell -Command "Get-NetTCPConnection -LocalPort 8001, 3001 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }"
timeout /t 1 /nobreak > nul

:: Step 1: Start Backend (FastAPI)
echo [+] Starting Backend (FastAPI on port 8001)...
start "VisionFlow: Backend" /d "%PROJECT_DIR%multimodal-logic-bridge" cmd /k "python main.py"

:: Step 2: Start Frontend (React on port 3001)
echo [+] Starting Frontend (React on port 3001)...
start "VisionFlow: Frontend" /d "%PROJECT_DIR%multimodal-logic-bridge\frontend" cmd /k "set PORT=3001 && npm start"

:: Step 3: Wait and Launch Browser
echo.
echo [!] Waiting 10 seconds for services to initialize...
timeout /t 10 /nobreak > nul

echo [+] Launching Browser (http://localhost:3001)...
start http://localhost:3001

echo.
echo ============================================================
echo   🚀 Services are initializing in separate windows.
echo   Keep those windows open to keep the project running.
echo ============================================================
echo.

endlocal
pause
