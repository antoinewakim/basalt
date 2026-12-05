@echo off
rem ada-run-fn.bat - serve this fork's sm_89 build over the Flash-Next pack, on port 8081 so a Strata still running
rem on 8080 can be compared against it. Change the port in basalt_config.json when you switch over for good.
setlocal

set ROOT=%~dp0
if not exist "%ROOT%models\Qwen3.8-FN-GSQ-RCO-IQ3_XXS.basalt" (
  echo no pack yet: run ada-convert-fn.bat first, with Strata stopped (the converter needs the memory).
  exit /b 1
)

rem basalt.exe dies with 0xC0000135 (a missing DLL, no message) unless the CUDA 13 runtime libraries are on PATH
set CUDAHOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5
if not exist "%CUDAHOME%\bin\cudart.lib" set CUDAHOME=%CUDA_PATH%
set "PATH=%CUDAHOME%\bin;%CUDAHOME%\bin\x64;%PATH%"

cd /d "%ROOT%"
bin\basalt.exe serve --config basalt_config.json
