@echo off
echo ======================================================================
echo Launching GridFlow-AI Live Multi-Grid Digital Twin Simulator...
echo ======================================================================
cd /d "D:\gridflow ai"
"D:\gridflow ai\venv\Scripts\python.exe" -m streamlit run app_simulator.py
pause
