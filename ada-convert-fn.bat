@echo off
rem ada-convert-fn.bat - turn this machine's Qwen3.8-Flash-Next GGUF into a .basalt pack the sm_89 build reads.
rem
rem It needs the .venv next to the repository (numpy) and room on disk: the pack is about the size of the GGUF.
rem Run it with Strata stopped: the converter holds a lot of memory, and this box has 63 GiB with Strata pinning most
rem of it. The drafter fetch is resumable; rerun the script to continue.
setlocal

set ROOT=%~dp0
set SRC=C:\AI-Models\ISTA-DASLab\Qwen3.8-Flash-Next-GSQ-RCO-GGUF
set GGUF=%SRC%\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
set MMPROJ=%SRC%\mmproj-Qwen3.8-Flash-Next-BF16.gguf
set OUT=%ROOT%models\Qwen3.8-FN-GSQ-RCO-IQ3_XXS.basalt
set PY=%ROOT%.venv\Scripts\python.exe

if not exist "%GGUF%" (
  echo not found: %GGUF%
  exit /b 1
)
if not exist "%PY%" (
  echo no .venv at %ROOT%.venv - create it:
  echo   py -3.12 -m venv .venv  and  .venv\Scripts\pip install -r requirements.txt
  exit /b 1
)
if not exist "%ROOT%models" mkdir "%ROOT%models"

cd /d "%ROOT%"

echo === 1/2  the MTP drafter's BF16 tensors (HTTP range reads of the checkpoint, resumable) ===
"%PY%" tools\convert\mtp_fetch.py fetch --out models\hf\mtp-bf16
if errorlevel 1 (
  echo mtp_fetch failed. Retry the script: fetch resumes where it stopped.
  exit /b 1
)

echo === 2/2  convert the GGUF (its shard 2, the PLE table, is found from shard 1) ===
"%PY%" tools\convert\convert.py ^
  --gguf "%GGUF%" ^
  --mmproj "%MMPROJ%" ^
  --mtp-source models\hf\mtp-bf16 ^
  --draft-vocab data\draft-vocab\qwen4-mtp.txt ^
  --out "%OUT%" ^
  --name "Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS"
if errorlevel 1 (
  echo convert failed. Read the last lines above; --dry-run shows the plan without writing.
  exit /b 1
)

echo.
echo pack: %OUT%
echo Then: ada-run-fn.bat   (it reads basalt_config.json, port 8081)
