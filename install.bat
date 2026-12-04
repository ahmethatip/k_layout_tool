@echo off
REM install.bat - Double-click to install Series Resistance Extractor (2.5D FEM) into KLayout on Windows
setlocal
set "REPO_DIR=%~dp0"
set "TARGET_DIR=%USERPROFILE%\KLayout\salt\series_r_fem"

echo Installing series_r_fem into: %TARGET_DIR%
if exist "%TARGET_DIR%" rmdir /s /q "%TARGET_DIR%"
mkdir "%TARGET_DIR%"

copy /y "%REPO_DIR%grain.xml" "%TARGET_DIR%\" >nul
copy /y "%REPO_DIR%README.md" "%TARGET_DIR%\" >nul
xcopy /e /i /y "%REPO_DIR%python" "%TARGET_DIR%\python" >nul
xcopy /e /i /y "%REPO_DIR%pymacros" "%TARGET_DIR%\pymacros" >nul
xcopy /e /i /y "%REPO_DIR%tech" "%TARGET_DIR%\tech" >nul

echo.
echo Installed successfully!
echo Restart KLayout and open:  Tools -^> Series Resistance Extractor (2.5D FEM)...  (Ctrl+Shift+R)
endlocal
