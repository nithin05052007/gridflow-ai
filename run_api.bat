@echo off
echo ======================================================================
echo Launching GridFlow-AI Real-Time Dispatch REST API Server...
echo ======================================================================
cd /d "D:\gridflow ai"
"D:\gridflow ai\venv\Scripts\python.exe" -m uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
pause
