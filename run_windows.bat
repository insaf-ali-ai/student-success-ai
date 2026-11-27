@echo off
setlocal
cd /d "%~dp0"
echo ==============================================
echo  Student Success Early-Warning System
echo  Designed and developed by Insaf
echo ==============================================
where python >nul 2>nul || (echo Python was not found. Install Python 3.11 to 3.13 from python.org and tick "Add to PATH". & pause & exit /b 1)
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv || (echo Could not create the virtual environment. & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
echo Installing requirements (first run only)...
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt || (echo Installation failed. See README, section Troubleshooting. & pause & exit /b 1)
echo Starting the app. A browser tab will open at http://localhost:8501
python -m streamlit run app.py
pause
