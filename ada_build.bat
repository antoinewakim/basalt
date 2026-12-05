@echo off
rem ada_build.bat - configure and build basalt for an NVIDIA Ada Lovelace (sm_89, RTX 40-series) card on Windows x64.
rem
rem   ada_build.bat                builds sm_89, waits at the end
rem   ada_build.bat nopause        same, for running from another script
rem   ada_build.bat nopause 89     explicit arch (89 is the only one this fork's main card accepts)
rem
rem Needs: Visual Studio 2022 with the "Desktop development with C++" workload, CUDA 13.x, CMake 3.24+, Ninja.
rem Everything is written to ada_build.log; the last line of that file says CONFIGURE FAILED, BUILD FAILED or BUILD OK.
rem The build folder is build-ada (gitignored), the programs land in build-ada\bin\.

setlocal enabledelayedexpansion

set NOPAUSE=%1
set ARCH=%2
if "%ARCH%"=="" set ARCH=89
if not "%ARCH%"=="89" if not "%ARCH%"=="120" (
  echo ada_build: arch %ARCH% is not supported. Use 89 (Ada) or 120 (Blackwell).
  exit /b 2
)

set ROOT=%~dp0
set LOG=%ROOT%ada_build.log
set BUILD=%ROOT%build-ada

echo === basalt build: CUDA arch sm_%ARCH% > "%LOG%"

rem ---- find Visual Studio and its x64 toolset ----
set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
if not exist "%VSWHERE%" (
  echo CONFIGURE FAILED: vswhere.exe is missing, so no Visual Studio was found. >> "%LOG%"
  echo Install Visual Studio 2022 Build Tools with the Desktop development with C++ workload. >> "%LOG%"
  goto :fail
)
set VSROOT=
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSROOT=%%i
if "%VSROOT%"=="" (
  echo CONFIGURE FAILED: Visual Studio has no C++ toolset ^(Microsoft.VisualStudio.Component.VC.Tools.x86.x64^). >> "%LOG%"
  echo Add the Desktop development with C++ workload in the Visual Studio Installer. >> "%LOG%"
  goto :fail
)
echo Visual Studio: %VSROOT% >> "%LOG%"
call "%VSROOT%\Common7\Tools\vsdevcmd.bat" -arch=x86 -host_arch=x64 >> "%LOG%" 2>&1
if errorlevel 1 (
  echo CONFIGURE FAILED: vsdevcmd.bat returned an error. >> "%LOG%"
  goto :fail
)

rem ---- CUDA on the path? ----
where nvcc > nul 2>&1
if errorlevel 1 (
  echo CONFIGURE FAILED: nvcc.exe is not on the PATH. Install the CUDA Toolkit 13.x, or add >> "%LOG%"
  echo   "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin" to PATH. >> "%LOG%"
  goto :fail
)
nvcc --version >> "%LOG%" 2>&1

rem ---- configure ----
cmake -S "%ROOT%." -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=%ARCH% -DBASALT_MODELS=all -DBUILD_TESTING=ON >> "%LOG%" 2>&1
if errorlevel 1 (
  echo CONFIGURE FAILED >> "%LOG%"
  goto :fail
)

rem ---- build. -k 0 keeps going past the first error so the log lists every failure at once ----
cmake --build "%BUILD%" -j -- -k 0 >> "%LOG%" 2>&1
if errorlevel 1 (
  echo BUILD FAILED >> "%LOG%"
  goto :fail
)

echo BUILD OK >> "%LOG%"
echo Built: %BUILD%\bin  (basalt.exe, basalt-bench.exe, basalt-probe.exe, basalt-vision.exe)
echo Full log: %LOG%
if "%NOPAUSE%"=="nopause" exit /b 0
pause
exit /b 0

:fail
echo See %LOG% for the first errors.
if "%NOPAUSE%"=="nopause" exit /b 1
pause
exit /b 1
