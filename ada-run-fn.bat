@echo off
rem ada-run-fn.bat - serve this fork's sm_89 build over the Flash-Next pack in basalt_config.json.
setlocal
call "%~dp0ada-paths.bat"

set ROOT=%~dp0
if exist "%ROOT%ada-paths.bat" call "%ROOT%ada-paths.bat"
if "%FN_PACK%"=="" set FN_PACK=models\Qwen3.8-FN-GSQ-RCO-IQ3_XXS.basalt
if not exist "%ROOT%%FN_PACK%" (
  echo no pack at %ROOT%%FN_PACK% - run ada-convert-fn.bat first, or point basalt_config.json at one you downloaded.
  exit /b 1
)

rem Windows only: basalt.exe exits with 0xC0000135 (a missing DLL, and no message) unless the CUDA 13 runtime
rem libraries are on PATH.
if "%CUDA_HOME%"=="" set CUDA_HOME=%CUDA_PATH%
set "PATH=%CUDA_HOME%\bin;%CUDA_HOME%\bin\x64;%PATH%"

cd /d "%ROOT%"
bin\basalt.exe serve --config basalt_config.json
