@echo off
rem ada-convert-fn.bat - turn a Qwen3.8-Flash-Next GGUF into a .basalt pack the sm_89 build reads.
rem
rem This machine's GGUF paths come from ada-paths.bat (untracked). Set FN_GGUF to the first shard of a split GGUF:
rem the converter finds the remaining shards, and the PLE table lives in the last one.
rem
rem Needs the .venv beside the repository (numpy) and room on disk: the pack is about the size of the GGUF. Run it
rem with the GPU serving stopped - the converter holds a lot of memory. The drafter fetch is resumable, so rerunning
rem this script continues where it stopped.
setlocal
call "%~dp0ada-paths.bat"

set ROOT=%~dp0
set PY=%ROOT%.venv\Scripts\python.exe

if "%FN_GGUF%"=="" (
  echo set FN_GGUF in ada-paths.bat to the first GGUF shard.
  exit /b 1
)
if not exist "%FN_GGUF%" (
  echo not found: %FN_GGUF%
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
  echo mtp_fetch failed. Run the script again: fetch resumes where it stopped.
  exit /b 1
)

echo === 2/2  convert the GGUF to a .basalt pack ===
set MMPROJ_ARG=--no-vision
if not "%FN_MMPROJ%"=="" if exist "%FN_MMPROJ%" set MMPROJ_ARG=--mmproj "%FN_MMPROJ%"
"%PY%" tools\convert\convert.py --gguf "%FN_GGUF%" %MMPROJ_ARG% ^
  --mtp-source models\hf\mtp-bf16 ^
  --draft-vocab data\draft-vocab\qwen4-mtp.txt ^
  --out %FN_PACK% --name "Qwen3.8-Flash-Next IQ3_XXS"
if errorlevel 1 (
  echo convert failed. The reason is in the lines above; add --dry-run to see the plan without writing.
  exit /b 1
)

echo.
echo pack: %ROOT%%FN_PACK%
echo then: ada-run-fn.bat   (reads basalt_config.json)
