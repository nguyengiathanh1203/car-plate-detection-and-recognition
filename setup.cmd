@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo License Recognition Web - Windows setup
echo Requires Python 3.12 or 3.13 (64-bit) and Internet access for the first installation.
echo.
if exist ".venv\Scripts\python.exe" goto validate

where py >nul 2>&1
if errorlevel 1 goto try_python
for %%V in (3.12 3.13) do (
  py -%%V -c "import sys,struct; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
  if not errorlevel 1 (
    py -%%V -m venv .venv
    if errorlevel 1 goto failed
    goto validate
  )
)

:try_python
where python >nul 2>&1
if errorlevel 1 goto missing_python
python -c "import sys,struct; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
if errorlevel 1 goto missing_python
python -m venv .venv
if errorlevel 1 goto failed

:validate
".venv\Scripts\python.exe" -c "import sys,struct; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
if errorlevel 1 goto wrong_environment
echo Installing application libraries. This can take several minutes.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-input -r "backend\requirements.txt"
if errorlevel 1 goto failed
echo.
echo Setup completed. Double-click run.cmd, then open http://127.0.0.1:8000
if /I not "%~1"=="--no-pause" pause
exit /b 0

:missing_python
echo Python 3.12 or 3.13 (64-bit) was not found.
echo Install Python 3.12 or 3.13 from https://www.python.org/downloads/windows/
echo Enable the Python launcher or Add python.exe to PATH, then run setup.cmd again.
goto failed

:wrong_environment
echo The existing .venv is not Python 3.12 or 3.13 (64-bit).
echo Use a freshly extracted folder and run setup.cmd again.
goto failed

:failed
echo.
echo Setup did not finish. Check the error above and your Internet connection.
if /I not "%~1"=="--no-pause" pause
exit /b 1
