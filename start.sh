#!/bin/bash

# Agentic Energy CPR - Streamlit Start Script
set -e

echo "🚀 Starting Agentic Energy CPR..."
echo ""

# Check if venv exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Running setup..."
    bash scripts/setup.sh
fi

# Activate venv
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
    echo "✅ Virtual environment activated"
elif [ -f ".venv/Scripts/activate" ]; then
    source .venv/Scripts/activate
    echo "✅ Virtual environment activated"
else
    echo "❌ Could not find activation script"
    exit 1
fi

# Check .env
if [ ! -f ".env" ]; then
    echo "❌ .env file not found"
    echo "   Please create .env from .env.example and fill in your Google Cloud credentials"
    exit 1
fi

# Check Google Cloud auth
if ! gcloud auth application-default print-access-token > /dev/null 2>&1; then
    echo "⚠️  Google Cloud credentials not set up"
    echo "   Run: gcloud auth application-default login"
    exit 1
fi
echo "✅ Google Cloud credentials found"

# Sync dependencies
echo ""
echo "📦 Syncing dependencies..."
uv sync --quiet

# Start Streamlit
echo ""
echo "🎨 Starting Streamlit app..."
echo "   Open browser: http://localhost:8501"
echo ""
streamlit run streamlit_app.py
