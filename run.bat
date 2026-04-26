@echo off
setlocal
cd /d "%~dp0"

echo [1/2] Running training pipeline...
python train.py
if errorlevel 1 (
    echo Training failed. Aborting app launch.
    exit /b 1
)

echo [2/2] Launching Streamlit app...
streamlit run app.py

