@echo off
setlocal
set "AUTOGPT_INSTALLER_SHA256=0d2b4fd0c06479978e4412fecb9297d5384c88b456e5f4564ca4225235cec8df"
set "AUTOGPT_INSTALLER=%TEMP%\autogpt-install-%RANDOM%%RANDOM%%RANDOM%.ps1"
set "AUTOGPT_INSTALLER_HASH_FILE=%AUTOGPT_INSTALLER%.sha256"
curl.exe --proto =https --proto-redir =https --tlsv1.2 -fsSL -o "%AUTOGPT_INSTALLER%" https://setup.agpt.co/install.ps1
if errorlevel 1 (
	del /f /q "%AUTOGPT_INSTALLER%" >nul 2>&1
	exit /b 1
)
"%SystemRoot%\System32\certutil.exe" -hashfile "%AUTOGPT_INSTALLER%" SHA256 2>nul | "%SystemRoot%\System32\findstr.exe" /r /c:"^[0123456789abcdefABCDEF][0123456789abcdefABCDEF ]*$" > "%AUTOGPT_INSTALLER_HASH_FILE%"
set "ACTUAL_SHA256="
for /f "usebackq delims=" %%H in ("%AUTOGPT_INSTALLER_HASH_FILE%") do (
	if defined ACTUAL_SHA256 (
		set "ACTUAL_SHA256=INVALID"
	) else (
		set "ACTUAL_SHA256=%%H"
	)
)
del /f /q "%AUTOGPT_INSTALLER_HASH_FILE%" >nul 2>&1
if not defined ACTUAL_SHA256 set "ACTUAL_SHA256=unavailable"
set "ACTUAL_SHA256=%ACTUAL_SHA256: =%"
if /i not "%ACTUAL_SHA256%"=="%AUTOGPT_INSTALLER_SHA256%" (
	echo Error: Downloaded installer SHA-256 mismatch ^(expected %AUTOGPT_INSTALLER_SHA256%, got %ACTUAL_SHA256%^). >&2
	del /f /q "%AUTOGPT_INSTALLER%" >nul 2>&1
	exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%AUTOGPT_INSTALLER%" %*
set "AUTOGPT_INSTALLER_EXIT=%ERRORLEVEL%"
del /f /q "%AUTOGPT_INSTALLER%" >nul 2>&1
exit /b %AUTOGPT_INSTALLER_EXIT%
