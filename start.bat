@echo off
REM Agentic Energy CPR - Streamlit Start Script

echo.
echo 🚀 Starting Agentic Energy CPR...
echo.

REM Check if venv exists
if not exist ".venv" (
    echo ❌ Virtual environment not found. Running setup...
    call scripts\setup.sh
    if errorlevel 1 exit /b 1
)

REM Activate venv
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
    echo ✅ Virtual environment activated
) else (
    echo ❌ Could not find activation script
    exit /b 1
)

REM Check .env
if not exist ".env" (
    echo ❌ .env file not found
    echo    Please create .env from .env.example and fill in your Google Cloud credentials
    exit /b 1
)

REM Check Google Cloud auth
gcloud auth application-default print-access-token > nul 2>&1
if errorlevel 1 (
    echo ⚠️  Google Cloud credentials not set up
    echo    Run: gcloud auth application-default login
    exit /b 1
)
echo ✅ Google Cloud credentials found

REM Sync dependencies
echo.
echo 📦 Syncing dependencies...
call uv sync --quiet
if errorlevel 1 exit /b 1

REM Start Streamlit
echo.
echo 🎨 Starting Streamlit app...
echo    Open browser: http://localhost:8501
echo.
python -m streamlit run streamlit_app.py



.venv\Scripts\activate
python -m streamlit run streamlit_app.py
