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

echo === 0/2  is the machine actually free? ===
rem The converter maps every GGUF shard and quantizes: tens of GiB of memory. It is the step that, run beside a live
rem serving engine, went over the Windows commit limit. -Convert asks about memory, not about VRAM: the converter
rem touches no kernel. To keep a copy of everything it prints: ada-convert-fn.bat > logs\ada-convert\convert.log 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%tools\ada-gpu-check.ps1" -Convert
if errorlevel 1 (
  echo.
  echo Stopped. The guard says what is still holding the memory. Nothing was read or written.
  echo If you just closed a serving engine, wait ten seconds and run this again - the driver hands the card back slowly.
  exit /b 1
)

echo === 1/2  the MTP drafter's BF16 tensors (HTTP range reads of the checkpoint, resumable) ===
"%PY%" tools\convert\mtp_fetch.py fetch --out models\hf\mtp-bf16
if errorlevel 1 (
  echo mtp_fetch failed. Run the script again: fetch resumes where it stopped.
  exit /b 1
)

echo === 2/2  convert the GGUF to a .basalt pack ===
set MMPROJ_ARG=--no-vision
if not "%FN_MMPROJ%"=="" if exist "%FN_MMPROJ%" set MMPROJ_ARG=--mmproj "%FN_MMPROJ%"
rem --draft-vocab wants int32 token ids, not the shipped text list: make the int32 form of data\draft-vocab\qwen4-mtp.txt
rem with the converter's own reader, then pass it. The draft head then scores 106056 rows instead of the whole 248320.
set DRAFT_ARG=
if exist data\draft-vocab\qwen4-mtp.int32 set DRAFT_ARG=--draft-vocab data\draft-vocab\qwen4-mtp.int32
if not defined DRAFT_ARG "%PY%" -c "import sys;sys.path.insert(0,'tools/convert');import convert;open('data/draft-vocab/qwen4-mtp.int32','wb').write(convert.qwen4_draft_vocab(248320))"
if exist data\draft-vocab\qwen4-mtp.int32 set DRAFT_ARG=--draft-vocab data\draft-vocab\qwen4-mtp.int32
"%PY%" tools\convert\convert.py --gguf "%FN_GGUF%" %MMPROJ_ARG% ^
  --mtp-source models\hf\mtp-bf16 %DRAFT_ARG% ^
  --out %FN_PACK% --name "Qwen3.8-Flash-Next IQ3_XXS"
if errorlevel 1 (
  echo convert failed. The reason is in the lines above; add --dry-run to see the plan without writing.
  exit /b 1
)

echo.
echo pack: %ROOT%%FN_PACK%
echo then: ada-run-fn.bat   (reads basalt_config.json)
