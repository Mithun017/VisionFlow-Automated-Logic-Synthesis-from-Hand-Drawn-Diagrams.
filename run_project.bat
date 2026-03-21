@echo off
setlocal

echo.
echo ============================================================
echo   🧠 VISIONFLOW: MULTIMODAL LOGIC BRIDGE STARTUP
echo ============================================================
echo.

:: Get the current directory to use as absolute path for new windows
set PROJECT_DIR=%~dp0

:: Step 1: Start Backend (FastAPI)
echo [+] Starting Backend (FastAPI)...
start "VisionFlow: Backend" cmd /k "cd /d %PROJECT_DIR%multimodal-logic-bridge && python main.py"

:: Step 2: Start Frontend (React)
echo [+] Starting Frontend (React on port 3001)...
start "VisionFlow: Frontend" cmd /k "cd /d %PROJECT_DIR%multimodal-logic-bridge\frontend && set PORT=3001 && npm start"

:: Step 3: Wait and Launch Browser
echo.
echo [!] Waiting 5 seconds for services to initialize...
timeout /t 5 /nobreak > nul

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
