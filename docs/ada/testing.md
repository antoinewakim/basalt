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
40 GiB, or commit headroom under 30 GiB. It prints every number it used, including each engine's pid, start time and
footprint, so "did I really stop it" and "what is holding memory" have answers. Change the four thresholds at the top
for a different box. `-Convert` is the mode for `convert.py`: same process and memory checks, **no VRAM requirement**,
because the converter runs kernels on no card at all. `-Report` measures and refuses nothing.

One incident worth writing down. At 11:29, seconds after a 22.5 GiB engine had been closed, the guard printed
`card: -6 MiB VRAM free of 50 MiB` and refused a conversion - `nvidia-smi` had answered `used 56, total 50` for a
24564 MiB card, which is what it says while the driver is still handing back a dead process's allocations. The
refusal was right to be suspicious and wrong about the numbers, and `-Convert` did not exist yet, so it looked like the
guard claiming memory was held when it was not. Now an answer the card cannot have is named as such, and the
conversion is not asked about VRAM. Two practical rules come out of it: **give the driver ten seconds after closing an
engine**, and **check that the engine really exited** - closing a window and stopping `strata.exe` are not the same
thing.

CPU-only work - building, reading code, editing kernels, `cmake --build`, the `-L cpu` tests - never touches the card
and needs none of this.

## Running the check yourself

`ada-verify.bat` is for the case where the machine's GPU normally belongs to something else and you, not the agent,
decide when it is free. Stop the serving engine, run it, start the engine again, and read `logs\ada-verify\`:

| File | What it holds |
| --- | --- |
| `build.log` | the sm_89 build |
| `ctest.log` | the GPU suite, minus the tests listed below |
| `bench.log` | `basalt-bench` on the pack: decode fixtures, 16K and 64K prefill, two repetitions |

It refuses to start anything unless `tools/ada-gpu-check.ps1` says the card and the memory are free.

**Excluded on purpose** - `tools/ada-skip-tests.txt`, read by `CMakeLists.txt`, which marks all 26 `DISABLED ON` when
`BASALT_CUDA_CC` is 89: `kda_*`, `kpool_parity`, `idx_*`, `mla_sparse_parity`, `cell_expand_parity`,
`head_transpose_parity`, `expert_sum_parity`, `window_gemm_parity`, `q8_wide_window_test`, `moe_ffn_parity`,
`fp8_gemm_test`, `e4m3_producers_test`, `bf16_chunk_test`, `moe_mxfp8_test`, `fp4_dense_tma_test`, `prefill_fp4_test`,
`narrow_bf16_parity`, `gemma4_kernels_parity`, `inkling2_dflash2_parity`, `inkling2_prompt_parity`,
`dec_moe_parity_nvfp4`, `dense_kv_k8v5_parity`, `hc_fused_parity`. All of them launch cubins this build compiles for
`sm_120a` only, which answers "no kernel image is available for execution on the device". Disabling them at configure
time is how `cmake/arm64.cmake` handles the tests of the x86 kernels on Arm64, so `ctest -L gpu` on an Ada build needs
no wrapper and no exclusion flag: it lists 203, runs 177, and reports 26 as Skipped - plus the 19 that skip
themselves at run time through upstream's own `SKIP_RETURN_CODE 77`.

It is a file rather than `-E 'a|b|c'` because of a batch-file trap worth recording: `cmd` reads `|` as a pipe even
inside `set "SKIP=a|b"`, and `set SKIP=a^|b` fails the same way, so the old line died with
`'kda_front_parity' is not recognized as an internal or external command` before ctest ever started. Carets that do
parse (`set "SKIP=a^|b"`) store the carets *in the value*, which turns the regex into `kda_parity^|...` and excludes
exactly one test. Note also that ctest resolves a relative `--exclude-from-file` against `--test-dir`, not the current
directory: pass it an absolute path.

**Known failures that are expected answers rather than bugs**, until the frozen hashes carry a per-capability value:
`ds41_router_parity` (Ada gives `f4ec7c76f483174c`, the test wants Blackwell's `3634b0999cf64e2a`),
`ds41_dspark_parity` (`9c13389dbf259e5f` vs `3be9ade2c87c72d7`), `gqa_window_parity` and `gqa_attn_parity` (frozen
hashes), and `prefill_mmq_mxfp4_test` (MXFP4 experts read through the integer MMQ path on Ada, so its tolerances are
Blackwell's). Those two 4090 hashes are the same values the published Ada ports record for the same kernels, which is
why they are treated as Ada's expected bits.

**`dm_table_put_parity` is the pageable-copy race `core/device_copy.hpp` describes, not an Ada difference.** Run 1
said `span copy, 1 changes: 1 entries differ (first 11243: 0000000000000000 vs 6527b5f50bb5e800)`; the rerun twenty
minutes later, same seed and same binary, said `IDENTICAL`. What differed is a plain `cudaMemcpyAsync`, no kernel is
involved. The test fills its two device tables with a pageable host-to-device copy on the **default** stream, then does
all its work on `cudaStreamNonBlocking` streams, which the default stream orders with nothing. `cudaMemcpy` from
pageable memory returns once the bytes are staged - the DMA to the destination may still be in flight - so the
192 KB init copy can land *after* an 8-byte span copy and put the entry's older value back. `device_copy`'s comment
names this exact sequence for an integrated GPU and cures it with `cudaStreamSynchronize(nullptr)`, which it skips on a
discrete card because upstream "has been seen to notice" nothing; run 1 ran while a serving engine was still on the
card, and a card busy with someone else's work is when a staged copy takes longest. Read it as: the check is flaky on
Windows when the card is shared, and the guard in `ada-verify.bat` is what makes it meaningful. If it fails again with
the card to itself, the fix is to give the test's own init copy a pinned source on stream `s`.

Worth knowing, because the engine has the same shape: `core/expert_cache.cpp` puts an expert blob with `device_copy`
from pageable memory and then launches on non-blocking streams. On a discrete card upstream accepts that; it is one
more reason not to run the suite beside another engine.

