@echo off
cd /d "%~dp0"
if not exist ".ct\Scripts\python.exe" python3.13 -m venv --system-site-packages .ct
if errorlevel 1 goto failed
set "PY=.ct\Scripts\python.exe"
"%PY%" -c "import torch,transformers; assert transformers.__version__=='4.57.3'" 2>nul
if errorlevel 1 "%PY%" -m pip install "transformers==4.57.3"
if errorlevel 1 goto failed
"%PY%" -c "import torch; print('CUDA available:',torch.cuda.is_available())"
if errorlevel 1 goto failed
"%PY%" lab.py %*
if not errorlevel 1 exit /b
:failed
echo Check README.md for setup and diagnostics.
pause
