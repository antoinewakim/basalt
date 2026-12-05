# Testing an Ada build on a box that is already serving something

This happened here and cost a live engine: the sm_89 GPU test suite (203 tests) ran while Strata was serving
Qwen3.8-Flash-Next on the same 4090. Strata died with

```
strata generate: expert arena: locked 1064 MiB via working-set minimum + VirtualLock; cudaHostRegister of the whole arena FAILED (out of memory)
strata serve: WARNING the Windows commit limit is 89.7 GiB (RAM + page file) and 1.7 GiB of it is left, but this run plans 2.0 GiB of host allocations
```

Basalt's tests are not polite neighbours. Each allocates device buffers and page-locked host arenas, `basalt-bench`
starts its own engine three times, and the suite runs dozens of binaries back to back. On 63 GiB of RAM with a
serving engine already pinning tens of GiB, the Windows commit limit is what breaks, and it breaks whatever is
holding the most memory - which was the engine answering the user.

## The rule

Nothing that touches the GPU runs until the card is free, and that is checked rather than assumed:

```powershell
powershell -NoProfile -File tools\ada-gpu-check.ps1 -- ctest --test-dir build-ada -L gpu --output-on-failure
powershell -NoProfile -File tools\ada-gpu-check.ps1 -- bin\basalt.exe serve --config basalt_config.json
```

`tools/ada-gpu-check.ps1` refuses (exit 77) when a serving engine is still running - `strata`, `strata-vision`,
`llama-server`, `llama-swap`, `vllm`, `ollama`, `basalt`, `ninfer` - or when free VRAM is under 20 GB, free RAM under
40 GiB, or commit headroom under 30 GiB. It prints what it measured, so a refusal is a fact and not a hunch. Change
the four thresholds at the top for a different box.

CPU-only work - building, reading code, editing kernels, `cmake --build`, the `-L cpu` tests - never touches the card
and needs none of this.
