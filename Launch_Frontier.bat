@echo off
setlocal
set "FRONTIER_ROOT=%~dp0"
if defined LOCALAPPDATA (
  set "FRONTIER_USER_DIR=%LOCALAPPDATA%\Frontier AI"
) else (
  set "FRONTIER_USER_DIR=%USERPROFILE%\.frontier"
)
if not exist "%FRONTIER_USER_DIR%" mkdir "%FRONTIER_USER_DIR%"
if not exist "%FRONTIER_USER_DIR%\settings.json" copy "%FRONTIER_ROOT%config\settings.example.json" "%FRONTIER_USER_DIR%\settings.json" >nul
if not exist "%FRONTIER_USER_DIR%\skills.json" copy "%FRONTIER_ROOT%config\skills.example.json" "%FRONTIER_USER_DIR%\skills.json" >nul
if not exist "%FRONTIER_USER_DIR%\mcp.json" copy "%FRONTIER_ROOT%config\mcp.example.json" "%FRONTIER_USER_DIR%\mcp.json" >nul
if not exist "%FRONTIER_USER_DIR%\model-capabilities.json" copy "%FRONTIER_ROOT%config\model-capabilities.example.json" "%FRONTIER_USER_DIR%\model-capabilities.json" >nul
set "FRONTIER_DATA_DIR=%FRONTIER_USER_DIR%\data"
set "FRONTIER_MODELS_DIR=%FRONTIER_USER_DIR%\models"
set "FRONTIER_SETTINGS=%FRONTIER_USER_DIR%\settings.json"
set "FRONTIER_SKILL_STATE=%FRONTIER_USER_DIR%\skills.json"
set "FRONTIER_SKILL_LAB_DIR=%FRONTIER_USER_DIR%\skill-lab"
set "FRONTIER_MCP_CONFIG=%FRONTIER_USER_DIR%\mcp.json"
set "FRONTIER_CAPABILITIES=%FRONTIER_USER_DIR%\model-capabilities.json"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist "%FRONTIER_ROOT%.venv\Scripts\python.exe" (
  echo Frontier's Python environment is missing. Follow INSTALLATION.md first.
  exit /b 1
)
pushd "%FRONTIER_ROOT%"
"%FRONTIER_ROOT%.venv\Scripts\python.exe" -m frontier %*
set "FRONTIER_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %FRONTIER_EXIT_CODE%
