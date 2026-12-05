@echo off
rem ada-verify.bat - the whole Ada check in one go, for running by hand on a machine where something else normally
rem owns the GPU. Stop the serving engine first (on this box: close the Strata window), run this, then start it
rem again. Everything it does lands in logs\ada-verify\*.log, so the run can be read afterwards.
rem
rem   ada-verify.bat              guard, build, convert if needed, GPU test suite, then basalt-bench
rem   ada-verify.bat noserve      the same (it never starts the server; that step is ada-run-fn.bat)
setlocal
call "%~dp0ada-paths.bat"
set ROOT=%~dp0
set LOGS=%ROOT%logs\ada-verify
if not exist "%LOGS%" mkdir "%LOGS%"

echo === 0/5  is the card actually free? ===
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%tools\ada-gpu-check.ps1"
if errorlevel 1 (
  echo.
  echo Stopped. The guard says what is still holding the card or the memory. Nothing was run.
  echo If you just closed a serving engine, wait ten seconds and run this again - the driver hands the card back slowly.
  exit /b 1
)

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\vsdevcmd.bat" -arch=x64 -host_arch=x64 -no_logo > nul
set CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5
set "PATH=%PATH%;C:\Program Files\CMake\bin;%CUDA_ROOT%\bin;%CUDA_ROOT%\bin\x64"
cd /d "%ROOT%"

echo === 1/5  build ===
cmake --build build-ada -j > "%LOGS%\build.log" 2>&1
if errorlevel 1 (
  echo build failed - %LOGS%\build.log
  exit /b 1
)

echo === 2/5  pack ===
if exist "%FN_PACK%" (
  echo pack already there: %FN_PACK%
) else (
  echo no pack yet. Run ada-convert-fn.bat by itself first - it is the long step, it reads the whole GGUF,
  echo and it needs the machine to itself. Then run ada-verify.bat again.
  exit /b 1
)

echo === 3/5  GPU test suite ===
rem tools/ada-skip-tests.txt is the list: tests whose kernels exist only as sm_120a cubins in this build (the window
rem GEMM, prefill_fp4, fp8_gemm, moe_mxfp8, narrow_bf16, the dense KV k8v5 prepare, the KDA / MLA / idx set) and the
rem NVFP4-grouped and Inkling fast paths Ada cannot run the Blackwell way. Asking an Ada card to launch them answers
rem "no kernel image is available", which is a fact about the card and not a result to read. A file rather than a
rem -E regex: cmd reads the | of an alternation as a pipe, in a batch file, even inside quotes.
ctest --test-dir build-ada -L gpu --exclude-from-file "%ROOT%tools\ada-skip-tests.txt" --output-on-failure --timeout 900 > "%LOGS%\ctest.log" 2>&1
echo tests done (exit %ERRORLEVEL%) - %LOGS%\ctest.log

echo === 4/5  bench the pack: this loads it end to end and measures it ===
rem The engine flags are the ones in basalt_config.json, so the bench measures the configuration the server will run
rem and not the engine's defaults (resident experts and the expert cache decide everything on a 24 GB card). -t first:
rem decode is the number that matters, and a bench with only -p never runs it. The prefill ladder starts small so a
rem depth that a 4090 cannot finish inside the verify window shows up as the first failing one rather than as a hang.
bin\basalt-bench.exe --model %FN_PACK% --kv int8 --spec 3 --expert-cache auto --resident-experts --vram-reserve-mib 1536 ^
  --rope-scaling yarn --rope-scale 2 --max-context 262144 -t conv,struct,prose -p 2048,8192,16384 -r 1 > "%LOGS%\bench.log" 2>&1
echo bench done (exit %ERRORLEVEL%) - %LOGS%\bench.log

echo === 5/5  serving is the step you do by hand ===
echo to actually talk to it: ada-run-fn.bat - it serves on the port in basalt_config.json and stays up until you
echo close it, which is why it is not in this script. Its output is what to read next.

echo.
echo logs: %LOGS%
echo start your serving engine again whenever you want it back.
