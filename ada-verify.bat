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
  echo no pack yet. Run ada-convert-fn.bat by itself first: it is the long step (it reads the whole GGUF), and it
  echo needs the machine to itself. Then run ada-verify.bat again.
  exit /b 1
)

echo === 3/5  GPU test suite ===
rem Excluded on purpose: tests of cubins this build compiles for sm_120a only (window_gemm, prefill_fp4, fp8_gemm,
rem moe_mxfp8, narrow_bf16, the dense KV k8v5 prepare, and the sm_120-only KDA / MLA / idx kernels). Asking an Ada
rem card to run them answers "no kernel image is available", which is a fact about the card and not a bug to read.
set SKIP=kda_parity|kda_front_parity|kda_norm_parity|kpool_parity|idx_score_parity|idx_select_parity|mla_sparse_parity|cell_expand_parity|head_transpose_parity|expert_sum_parity|window_gemm_parity|q8_wide_window_test|moe_ffn_parity|fp8_gemm_test|e4m3_producers_test|bf16_chunk_test|moe_mxfp8_test|fp4_dense_tma_test|prefill_fp4_test|narrow_bf16_parity|gemma4_kernels_parity|inkling2_dflash2_parity|inkling2_prompt_parity|dec_moe_parity_nvfp4|dense_kv_k8v5_parity|hc_fused_parity
ctest --test-dir build-ada -L gpu -E "%SKIP%" --output-on-failure --timeout 900 > "%LOGS%\ctest.log" 2>&1
echo tests done (exit %ERRORLEVEL%) - %LOGS%\ctest.log

echo === 4/5  bench the pack: this loads it end to end and measures it ===
bin\basalt-bench.exe --model %FN_PACK% -p 16384,65536 -r 2 > "%LOGS%\bench.log" 2>&1
echo bench done (exit %ERRORLEVEL%) - %LOGS%\bench.log

echo === 5/5  serving is the step you do by hand ===
echo to actually talk to it: ada-run-fn.bat   (it serves on the port in basalt_config.json and stays up until you
echo close it, which is why it is not in this script). Its output is what to read next.

echo.
echo logs: %LOGS%
echo start your serving engine again whenever you want it back.
