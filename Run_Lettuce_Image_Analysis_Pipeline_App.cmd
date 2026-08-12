@echo off
setlocal
cd /d "%~dp0"

echo Starting Lettuce Image Analysis App...
echo.

where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    python "%~dp026_06_30_lettuce_image_analysis_script.py" %*
) else (
    echo Python was not found in PATH.
    echo Please install Python and try again.
    pause
    exit /b 1
)

if errorlevel 1 (
    echo.
    echo The app closed with an error.
    pause
    exit /b 1
)

echo.
echo Analysis completed successfully. Press any key to close.
pause

exit /b 0
