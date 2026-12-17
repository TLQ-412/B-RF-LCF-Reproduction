@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1
where py >nul 2>nul
if errorlevel 1 goto direct
py -3.11 -c "import sys" >nul 2>nul
if errorlevel 1 goto direct
py -3.11 -B -u review.py review --open %*
goto done
:direct
python -B -u review.py review --open %*
:done
set "code=%errorlevel%"
if not "%code%"=="0" (
  echo See the message above. Python 3.11 is required.
  pause
)
popd
exit /b %code%
