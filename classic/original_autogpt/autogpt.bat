@echo off

where /Q uv
if errorlevel 1 (
    echo uv not found. Please install it: https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /B 1
)

rem This installs or updates everything that is needed first
uv run --no-dev autogpt %*
pause
