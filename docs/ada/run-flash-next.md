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

**What this box produced.** `mtp_fetch.py fetch` (4.86 GiB, 31 tensors) then `convert.py` wrote **18 sections, 74.381 GiB in 268 s**:
`experts` 39.966, `gguf` 30.656, `dense` 1.432, `vision/mmproj` 0.845, `hc8` 0.664, `mtp/experts` 0.659,
`mtp/dense` 0.108, plus the tokenizers, the two index sections, `mtp/draft_vocab` and `meta`. `meta.gguf_kv` reads
back `general.architecture qwen4exp`, 248320 tokens, `tokenizer.ggml.pre qwen35`.

**A pack, not an NVFP4 pack.** On Ada the NVFP4 experts would read through the integer MMQ path with larger scratch
buffers and different rounding than Blackwell; the IQ and K-quant formats use the same kernels upstream. Start with
IQ3_XXS, IQ3_S, IQ4_XS or Q4_K on a 24 GB card.

**What `meta.mtp.dense.tuning` says about your drafter.** A pack built from a GGUF carries `{"tuning": None}`: the
draft layer is the checkpoint's own BF16 tensors, quantized. The packs with a self-distilled MTP layer carry a tuned
`mtp/dense`, and `--mtp-dense FILE` is how one goes into a pack you convert yourself - the file comes out of an
official `.basalt`, so on a machine without one the drafter stays untuned. That is the speed the header warning is
about. The quantizing itself is reproducible: two tools working on the same fetched tensors produce identical bytes -
the `mtp/dense` and `mtp/experts` of the pack written here match, SHA-256 for SHA-256, the drafter sections the
serving engine on this box had already prepared from the same manifest.

## 4. `basalt_config.json`

```json
{
  "version": 2,
  "models": [
    { "model": "models/MODEL.basalt", "gpu": "0", "kv": "int8",
      "max-context": 262144, "vision": "dynamic" }
  ],
  "engine": { "resident-experts": true, "vram-reserve-mib": 700 },
  "server": { "host": "127.0.0.1", "port": 8081 }
}
```

That is upstream's `docs/configuration/examples.md` "One GPU and RAM" shape, with the fork's own pack path and a port
that does not collide with whatever else is serving on 8080. **Nothing else is set.** Every other key is left at the
engine's own default on purpose, because Ada's whole story is that it takes upstream's paths rather than a special
configuration of its own: `expert-cache` is `auto`, `prefill` is `auto`, `spec` is the model's default (8 for an MTP
pack), `kv` is stated because `int8` halves the VRAM the experts and the sessions need on a 24 GB card, and
`rope-scaling` stays off - YaRN is for contexts *past* the trained 262,144 and it changes short prompts' output too, so
a pack run at its trained length does not use it.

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
