# Running Qwen3.8-Flash-Next on an Ada card

What the sm_89 build needs, in the order it needs it. Paths are placeholders; the pack name is whatever
`convert.py` writes.

## 1. Build

```bat
ada_build.bat nopause
```

Programs land in `build-ada\bin\`, and the tree's own `bin\` holds the four programs the server expects:
`basalt.exe`, `basalt-bench.exe`, `basalt-probe.exe`, `basalt-vision.exe`.

## 2. A Python environment beside the repository

The server is Python, and `bin/basalt serve` uses `.venv` in the repository when it is there:

```bat
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

numpy is also what registers the IQ parity fixtures with ctest (gguf-py is vendored as `tools/ggufq.py`, so it is
not a pip install).

## 3. A `.basalt` pack

From a GGUF (split shards are discovered from the first one; the PLE table lives in the last shard):

```bat
.venv\Scripts\python tools\convert\mtp_fetch.py fetch --out models\hf\mtp-bf16
.venv\Scripts\python -c "import sys;sys.path.insert(0,'tools/convert');import convert;open('data/draft-vocab/qwen4-mtp.int32','wb').write(convert.qwen4_draft_vocab(248320))"
.venv\Scripts\python tools\convert\convert.py --gguf MODEL-00001-of-00002.gguf --mmproj mmproj-BF16.gguf ^
    --mtp-source models\hf\mtp-bf16 --draft-vocab data\draft-vocab\qwen4-mtp.int32 ^
    --out models\MODEL.basalt --name "MODEL"
```

`mtp_fetch.py fetch` is resumable (it range-reads the drafter's 31 BF16 tensors out of the checkpoint's shards and
checks every one against SHA256), and `convert.py --dry-run` prints the plan without writing. `--draft-vocab` wants
**int32 ids**, not the text list shipped in `data\draft-vocab\qwen4-mtp.txt`: the one-liner above writes the packed
form of it with `convert.py`'s own reader (106056 ids for a 248320-token vocabulary: the 40282 base ids, then the
65774 added ones, in that order). Without it the draft head scores all 248320 rows per step instead. A pack built from a
GGUF without the official tuned drafter is slower than the official file. Ready-made packs:
[huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) -
`Qwen3.8-FN-UD-IQ3_XXS.basalt` is 88 GB, so converting a GGUF you already have is usually the cheaper route.

**A pack, not an NVFP4 pack.** On Ada the NVFP4 experts would read through the integer MMQ path with larger scratch
buffers and different rounding than Blackwell; the IQ and K-quant formats use the same kernels upstream. Start with
IQ3_XXS, IQ3_S, IQ4_XS or Q4_K on a 24 GB card.

## 4. `basalt_config.json`

```json
{
  "version": 2,
  "models": [
    { "model": "models/MODEL.basalt", "gpu": "0", "kv": "int8",
      "max-context": 262144, "spec": 3, "vision": "dynamic" }
  ],
  "engine": { "expert-cache": "auto", "prefill": "auto", "resident-experts": true,
              "vram-reserve-mib": 1536, "rope-scaling": "yarn", "rope-scale": 2 },
  "server": { "port": 8081 }
}
```

`resident-experts` is the setting that makes a 24 GB card run a model whose experts are bigger than 24 GB: what VRAM
does not hold stays page-locked in system RAM, and `expert-cache: auto` takes what fits after the weights, the
sessions and the reserve. With 64 GB of RAM expect a few tens of GiB pinned; if that is not enough, experts spill to
the SSD and decode slows down - check the load lines.

## 5. Put the CUDA runtime on PATH

Windows, not Linux: `basalt.exe` exits with `0xC0000135` - a missing DLL, **with no message at all** - unless
`cudart` and `cublas` are findable. Add the toolkit's `bin` and `bin\x64` to PATH (or copy the DLLs beside the
binaries):

```bat
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;%PATH%"
```

`ada_build.bat` does this for the build; a launcher has to do it too.

## 6. Serve

```bat
bin\basalt.exe serve --config basalt_config.json
```

The server listens on 127.0.0.1 with the OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic
(`/v1/messages`) APIs. Then measure it:

```bat
bin\basalt-bench.exe --model models\MODEL.basalt
bin\basalt-bench.exe --model models\MODEL.basalt -p 16384,65536 -r 3
```

`basalt-bench` starts the engine beside it and reads the tokenized fixtures from `data/bench`. A card that drives the
desktop moves VRAM between starts, which changes what `expert-cache: auto` takes and can change greedy output run to
run: pin `expert-cache` and `vram-reserve-mib` when you want numbers that repeat, and keep a power limit set (the
published 4090 numbers of every Ada fork were taken at 450 W).
