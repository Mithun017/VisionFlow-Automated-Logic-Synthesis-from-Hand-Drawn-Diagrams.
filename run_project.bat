@echo off
setlocal

echo.
echo ============================================================
echo   🧠 VISIONFLOW: MULTIMODAL LOGIC BRIDGE STARTUP
echo ============================================================
echo.

:: Get the current directory to use as absolute path for new windows
set PROJECT_DIR=%~dp0

echo [+] Cleaning up existing processes on ports 8001 and 3001...
:: Kill anything on port 8001 (Backend)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8001 ^| findstr LISTENING') do (
    echo [!] Terminating process on port 8001 (PID: %%a)...
    taskkill /f /pid %%a 2>nul
)
:: Kill anything on port 3001 (Frontend)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :3001 ^| findstr LISTENING') do (
    echo [!] Terminating process on port 3001 (PID: %%a)...
    taskkill /f /pid %%a 2>nul
)
timeout /t 1 /nobreak > nul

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
