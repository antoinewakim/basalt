@echo off
rem ada_build.bat - configure and build basalt for an NVIDIA Ada Lovelace (sm_89, RTX 40-series) card on Windows x64.
rem
rem   ada_build.bat                builds sm_89, waits at the end
rem   ada_build.bat nopause        same, for running from another script
rem   ada_build.bat nopause 89     explicit arch (89 for Ada, 120 for a Blackwell comparison build)
rem
rem Needs: Visual Studio 2022 with the "Desktop development with C++" workload, CUDA 13.x, CMake 3.24+, Ninja.
rem Visual Studio ships its own CMake and Ninja, so a Build Tools install is usually enough on its own.
rem Everything goes to ada_build.log; its last line says CONFIGURE FAILED, BUILD FAILED or BUILD OK.
rem The build folder is build-ada (gitignored) and the programs land in build-ada\bin\.
rem
rem The flow is label-based on purpose. Parenthesized if-blocks break when a path that contains "(x86)" is expanded
rem into one, and every Visual Studio path does. PATH is only ever appended to, for the same reason as in the
rem comments below: a long PATH must not push the MSVC directories out of the 8191 characters cmd keeps, which is
rem what makes nvcc answer "Cannot find compiler 'cl.exe' in PATH".

set NOPAUSE=%1
set ARCH=%2
if "%ARCH%"=="" set ARCH=89
if "%ARCH%"=="89" goto :arch_ok
if "%ARCH%"=="120" goto :arch_ok
echo ada_build: arch %ARCH% is not supported. Use 89 (Ada) or 120 (Blackwell).
exit /b 2

:arch_ok
set ROOT=%~dp0
set LOG=%ROOT%ada_build.log
set BUILD=%ROOT%build-ada
echo === basalt build: CUDA arch sm_%ARCH% > "%LOG%"

rem ---- Visual Studio: find it, then set up its x64 C++ toolset (cl, the UCRT includes and libs) ----
set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
if not exist "%VSWHERE%" goto :no_vs
set VSROOT=
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSROOT=%%i
if not defined VSROOT goto :no_cpp
call "%VSROOT%\Common7\Tools\vsdevcmd.bat" -arch=x64 -host_arch=x64 -no_logo >> "%LOG%" 2>&1
call :log Visual Studio: %VSROOT%
where cl > nul 2>&1
if errorlevel 1 goto :no_cl

rem ---- CUDA: CUDA_PATH if the toolkit set it, else the newest installed v* directory, appended to PATH ----
set CUDA_ROOT=%CUDA_PATH%
if exist "%CUDA_ROOT%\bin\nvcc.exe" goto :cuda_ready
set CUDA_ROOT=
set CUDA_BASE=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA
for /f "delims=" %%v in ('dir /b /ad /o-n "%CUDA_BASE%\v*" 2^>nul') do call :try_cuda "%CUDA_BASE%\%%v"
if not defined CUDA_ROOT goto :no_cuda
:cuda_ready
set "PATH=%PATH%;%CUDA_ROOT%\bin;%CUDA_ROOT%\bin\x64"
call :log CUDA: %CUDA_ROOT%
nvcc --version >> "%LOG%" 2>&1

rem ---- cmake and ninja: PATH, then what Visual Studio ships, then winget's ----
where cmake > nul 2>&1
if not errorlevel 1 goto :have_cmake
set "PATH=%PATH%;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
where cmake > nul 2>&1
if not errorlevel 1 goto :have_cmake
set "PATH=%PATH%;%ProgramFiles%\CMake\bin"
where cmake > nul 2>&1
if errorlevel 1 goto :no_cmake
:have_cmake
where ninja > nul 2>&1
if not errorlevel 1 goto :have_ninja
set "PATH=%PATH%;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
where ninja > nul 2>&1
if not errorlevel 1 goto :have_ninja
for /f "delims=" %%d in ('dir /b /ad /o-n "%LOCALAPPDATA%\Microsoft\WinGet\Packages\Ninja-build.Ninja_*" 2^>nul') do call :try_ninja "%LOCALAPPDATA%\Microsoft\WinGet\Packages\%%d"
where ninja > nul 2>&1
if errorlevel 1 goto :no_ninja
:have_ninja

rem ---- configure. An Ada build names 89; target_arch.cmake takes 89, 120 and 121 and refuses anything else ----
cmake -S "%ROOT%." -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=%ARCH% -DBASALT_MODELS=all -DBUILD_TESTING=ON >> "%LOG%" 2>&1
if errorlevel 1 goto :configure_failed

rem ---- build. -- -k 0 keeps ninja going past the first error so the log lists every failure at once ----
cmake --build "%BUILD%" -j -- -k 0 >> "%LOG%" 2>&1
if errorlevel 1 goto :build_failed

echo BUILD OK >> "%LOG%"
echo Built: %BUILD%\bin  (basalt.exe, basalt-bench.exe, basalt-probe.exe, basalt-vision.exe)
echo Full log: %LOG%
if "%NOPAUSE%"=="nopause" exit /b 0
pause
exit /b 0

:try_cuda
if defined CUDA_ROOT goto :eof
if exist "%~1\bin\nvcc.exe" set CUDA_ROOT=%~1
goto :eof

:try_ninja
set NINJA_DIR=
if exist "%~1\ninja.exe" set NINJA_DIR=%~1
if not defined NINJA_DIR goto :eof
set "PATH=%PATH%;%NINJA_DIR%"
goto :eof

:log
echo %* >> "%LOG%"
goto :eof

:no_vs
call :log CONFIGURE FAILED: vswhere.exe is missing, so no Visual Studio was found.
call :log Install Visual Studio 2022 Build Tools with the Desktop development with C++ workload.
goto :fail
:no_cpp
call :log CONFIGURE FAILED: Visual Studio has no C++ toolset, component Microsoft.VisualStudio.Component.VC.Tools.x86.x64
call :log Add the Desktop development with C++ workload in the Visual Studio Installer.
goto :fail
:no_cl
call :log CONFIGURE FAILED: cl.exe is not on PATH after vsdevcmd.bat ran.
goto :fail
:no_cuda
call :log CONFIGURE FAILED: no CUDA Toolkit 13.x found: CUDA_PATH is unset and no nvcc.exe under %CUDA_BASE%\v*
goto :fail
:no_cmake
call :log CONFIGURE FAILED: cmake.exe was found on neither PATH, Visual Studio, nor %ProgramFiles%\CMake\bin
goto :fail
:no_ninja
call :log CONFIGURE FAILED: ninja.exe was found on neither PATH, Visual Studio, nor winget's package folder
call :log Or drop the -G Ninja and configure with -G "NMake Makefiles" instead.
goto :fail
:configure_failed
echo CONFIGURE FAILED >> "%LOG%"
goto :fail
:build_failed
echo BUILD FAILED >> "%LOG%"
goto :fail

:fail
echo See %LOG% for the first errors.
if "%NOPAUSE%"=="nopause" exit /b 1
pause
exit /b 1
