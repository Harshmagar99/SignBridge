@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
set "PY=.venv\Scripts\python.exe"
if not exist .venv\ready (
  "%PY%" -m pip install -r requirements.txt || goto fail
  echo installed>.venv\ready
)
if not exist models\sign_model.pkl "%PY%" -m src.setup_model
if not exist models\sign_model.pkl goto fail
"%PY%" -m streamlit run app.py
:fail
pause
