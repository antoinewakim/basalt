# Ada (sm_89, RTX 40-series) port notes

Upstream [Basalt](https://github.com/jesdga95/basalt) is Blackwell-only: [CONTRIBUTING.md](../../CONTRIBUTING.md)
states "CUDA on Blackwell (sm_120) only" and accepts an older NVIDIA card solely as a peer expert tier
(`-DPEER_ADA=ON`). **This fork exists to break that rule on purpose**: the RTX 40-series is the main card.
Nothing here is a pull request candidate for upstream.

## What this build accepts

`cmake/target_arch.cmake` takes `89` next to `120` and `121`, and `include/basalt/core/cuda_cc.hpp` then makes
every "is this card ours" check read that capability, so `src/program/gpu_select.cpp` accepts an sm_89 card as the
main card without touching a model file. A Blackwell build is untouched: 120 stays the default and `-DPEER_ADA=ON`
means what it meant upstream.

```bat
ada_build.bat                      rem Windows: configures -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all, logs to ada_build.log
```

```sh
cmake -S . -B build-ada -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build-ada -j
```

## What sm_89 does not have

Everything an Ada build fails on is one of these:

| Missing on 8.9 | Added in | Where the engine uses it |
| --- | --- | --- |
| Thread-block clusters, distributed shared memory | sm_90 | `dec_gdn_rec`, fused GDN recurrence/norm, Inkling's window attention, sampler and qsa_select kernels |
| TMA / `cp.async.bulk`, mbarrier `expect_tx` / `try_wait`, bulk prefetch | sm_90 | dense `dense_tc` bulk variants, staged expert rows, L2 read-aheads, `hc8` reads |
| `griddepcontrol` (programmatic dependent launch), `fence.proxy.async` | sm_90 | the launch chains between a layer's kernels |
| `mul.bf16x2` | sm_90 | BF16 arithmetic in the dense stack |
| Block-scaled MMAs, `cvt e2m1`, `cvt.rn.bf16x2.e4m3x2` | sm_120a / sm_100+ | NVFP4 and MXFP8 experts, `prefill_fp4`, `window_gemm`, `prefill_fp8`, `kernels_tile` |

Ada does have int8, bf16, f16 and plain `e4m3 mma.sync`, `cp.async`, and 99 KB opt-in shared memory per block.
Note the trap: 8.9's `e4m3` mma aligns products to the largest value in a 14-bit window that also holds the
accumulator, so a W8A8 product loses bits there (f16 mma keeps 25). A W8A8 prompt GEMM on Ada decodes its codes to
f16 and runs f16 `mma.sync` with fp32 accumulation instead.

## The pattern every fix follows

1. Wrap the sm_90+ instructions in `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` (or a local
   `DM_SM90_ONLY` / `REC_NO_CLUSTER` / `INK_NO_CLUSTER` macro) and let that path `__trap()` below it.
2. Add a **runtime** predicate that reads the device's compute capability and picks a fallback kernel, so the trap
   is never launched: `fp4_tensor_cores()`, `tc_bulk_ok()`, `pdl_kernel_ok()`, `hc_fused_supported()`,
   `dec_gdnf_mode()`.
3. Keep the fallback's arithmetic as close to the Blackwell kernel as the instruction set allows, and prove it with
   that kernel's own parity test, run on the Ada card. Where Ada must round differently, the test's frozen hash
   takes an Ada value below 9.0 and upstream's from 9.0 up.

Builds are whole-program (no `-rdc`), so an unreachable `__device__` helper is dropped: only code reachable from a
compiled kernel needs to compile for 8.9.

## Consequences a user should know

- **NVFP4 packs run through the integer MMQ path**, not FP4 tensor instructions. Numerics differ from a Blackwell
  run, and long prompts need larger MMQ scratch buffers, so automatic fitting may pick smaller chunks. IQ3_S, IQ4_XS,
  Q4_K, Q5_K and the other K-quants use the same kernels as upstream and are the better starting point on a 4090.
- **A 4090 has 24 GB, not 32.** Experts that do not fit stay in page-locked system RAM; keep enough RAM that nothing
  spills to SSD.
- **No PDL and no clusters** means the fused persistent chains are replaced by separate kernels, or by one persistent
  kernel built for 8.9, and lazy read-aheads that would deadlock without `griddepcontrol` are launched alone instead.
- DeepSeek-V4.1-Flash, Hy4-flash and Inkling 2 Mini carry no cluster or FP4 instruction in most of their kernels, so
  they port cheaply; Qwen3.8-Flash-Next's GDN chains and the dense 27B stack are where the work is.

## Status

See [build-log.md](build-log.md) for the run-by-run numbers and the per-file plan for what is left.

| Step | State |
| --- | --- |
| CMake and the card checks accept sm_89 as the main card | done |
| Windows build helper `ada_build.bat` | done, proven on Windows 11 with CUDA 13.5.37 and MSVC 19.44 |
| Configure for 89 with all nine models | done |
| Compile for 89 | **1192 of 1199 targets build.** 7 files left, all of them the sm_90 block-cluster machinery |
| Per-kernel sm_89 fallbacks and their parity tests on the card | not run yet |
| End-to-end pack run, quality gate (PPL / KLD / top-1), speed | not measured |

Treat this fork as a build target that is close to compiling, not as a working engine yet.

## Prior art worth reading before you fix a kernel

- [FahadAlAlawi/basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) and its
  [Ada port notes](https://github.com/FahadAlAlawi/basalt-RTX40/blob/main/notes/ADA_PORT_NOTES.md) - an Ada-only
  build line with prebuilt Windows and Linux archives.
- [Ex3c4Def/basalt_ada, branch `fork_4090`](https://github.com/Ex3c4Def/basalt_ada/tree/fork_4090) - the most
  detailed 4090 port log: per-kernel fallbacks, A/B measurements at 450 W, quality gates on a 4090.
- [nixcat-dev/adamant](https://github.com/nixcat-dev/adamant) - Ada and Ampere ports, with a 4090-vs-Strata report.
- [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) - sm_89 fast paths and long-context elastic KV.
