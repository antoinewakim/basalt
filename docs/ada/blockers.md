# sm_89 compile blockers, measured from this tree

Scanned at commit `0459d66` (Basalt 0.6.2) with the fork's CMake changes applied. A "blocker" is a reference to an
instruction or intrinsic that Ada does not have: `cp.async.bulk`, `mbarrier`, `griddepcontrol`, `cluster_group` /
`cg::`, `fence.proxy.async`, `setmaxnreg`, `e2m1`, `e4m3x2`. **Guards** counts the `__CUDA_ARCH__ >= 900/1000/1200`
gates the file already carries (upstream's `-DPEER_ADA=ON` work put some of them there).

**48 files, 325 blocker references.**

| Blockers | Guards | File | First move |
| ---: | ---: | --- | --- |
| 24 | 10 | `src/models/qwen4exp/kernels/dense_tc.cu` | already partly Ada-gated: give the bulk-copy variants a `tc_bulk_ok()` runtime refusal |
| 22 | 4 | `src/kernels/cuda/nvfp4_grouped_mma.cuh` | E2M1 codes through a byte-permute table, int8 `mma.sync` dot |
| 20 | 0 | `src/prefill/fp4_dense.cu` | f16 `mma.sync` + fp32 accumulation, or route to the MMQ path |
| 18 | 0 | `include/basalt/kernels/narrow_bf16.cuh` | replace `cvt.rn.bf16x2.e4m3x2` / `mul.bf16x2` with f16 decode + `fma.rn.bf16x2` |
| 17 | 0 | `src/models/deepseek41/kernels/prefill_attn.cu` | split the cluster window attention into per-block kernels |
| 15 | 0 | `src/models/qwen4exp/kernels/hc_fused.cu` | `hc_fused_supported()` already answers per device; add the 8.9 fused read or fall back to `hc8_gr` |
| 15 | 0 | `src/prefill/moe_fp4.cu` | build for `89-real` and refuse it at runtime; NVFP4 prompts go to `mmq_nvfp4` |
| 14 | 0 | `src/prefill/fp8_gemm.cu` | 8.9's e4m3 mma keeps too few bits: decode to f16, f16 mma, fp32 sums |
| 12 | 1 | `src/models/qwen4exp/kernels/qsa_select.cu` | cluster kernels already check the major; cover the rest |
| 11 | 0 | `src/models/deepseek41/kernels/cache_rows.cuh` | drop the bulk copy staging, use `cp.async` per line |
| 11 | 2 | `src/kernels/cuda/expert_tile.cuh` | tile kernels are sm_120a: refuse below 9.0, keep the grouped stream path |
| 11 | 0 | `src/kernels/cuda/gdn_window.cu` | `REC_NO_CLUSTER` form + `dec_gdn_rec_split` / `dec_gdn_rec_norm` (same bits) |
| 11 | 0 | `src/prefill/q8_gemm.cu` | a `gemm_ada_kernel` with the same tiles, loaded by `cp.async` |
| 9 | 2 | `src/models/qwen4exp/kernels/dec_moe.cuh` | the peer path is already Ada-built; make the main path use it |
| 8 | 0 | `src/models/deepseek41/kernels/test_util.hpp` | frozen hashes need an Ada value below 9.0 |
| 7 | 0 | `src/models/ernie55/kernels/mla_dsa.cu` | per-block window form below 9.0 |
| 7 | 2 | `src/models/qwen4exp/kernels/qsa_mid.cu` | `qsa_qproj_half` stays off below 9.0 |
| 6 | 0 | `src/models/inkling2/kernels/prompt_parity.cpp` | test only: gate on capability |
| 6 | 1 | `src/models/qwen4exp/kernels/attn_chain_kernel.cuh` | split the cluster chain |
| 6 | 0 | `src/kernels/cuda/window_gemm.cuh` | `cp.async` + bf16 mma; NVFP4 codes decode by table |
| 6 | 0 | `src/models/inkling2/kernels/kv_nvfp4_parity.cu` | test only |
| 5 | 0 | `include/basalt/kernels/kv_fp4.cuh` | E2M1 via table |
| 5 | 0 | `src/models/ernie55/kernels/hca.cu` | falls back to `hca_attention_gqa512_kernel` already |
| 5 | 0 | `src/models/hy4flash/kernels/mla.cu` | f16 mma, no bulk copies |
| 5 | 0 | `src/models/inkling2/kernels/kernels_parity.cpp` | test only |
| 4 | 0 | `src/kernels/cuda/window_gemm_sliced.cuh` | as `window_gemm.cuh` |
| 4 | 0 | `src/models/inkling2/kernels/attn.cu` | upstream's split+combine below 9.0 |
| 3 | 0 | `include/basalt/kernels/mma_f16.cuh` | check the mma shapes against 8.9 |
| 3 | 2 | `include/basalt/kernels/pdl.hpp` | `pdl_kernel_ok()`: plain launches below 9.0 |
| 3 | 0 | `src/models/qwen4exp/kernels/hc8_gr.cu` | one persistent 8.9 read, or the three separate kernels |
| 3 | 0 | `src/kernels/cuda/nvfp4_planes.cu` | software E2M1 rounding (already there for the quantizer) |
| 3 | 0 | `src/models/deepseek41/engram_rows_test.cpp` | test only |
| 3 | 0 | `src/models/deepseek41/dspark_kernels.cu` | q8_1 activations + dp4a |
| 3 | 0 | `src/models/deepseek41/kernels/attn_index.cu` | compile without the cluster, run a block-a-token kernel |
| 3 | 0 | `src/kernels/cuda/dense_ops.cu` | flat form of the gating below 9.0 |
| 3 | 0 | `src/models/inkling2/kernels/attn_prompt.cu` | per-block below 9.0 |
| 2 | 0 | `src/models/inkling2/kernels/glue.cu` | grouped stream grid to per-tile kernels |
| 2 | 0 | `src/models/qwen4exp/kernels/kv_q4.cu` | table decode |
| 1 | 0 | `src/kernels/cuda/gqa_attn.cu` | `gqa_attn_parity` needs the 4090's own bits |
| 1 | 0 | `include/basalt/artifact/dequant.hpp` | E2M1 table |
| 1 | 0 | `include/basalt/prefill/fp4_dense.hpp` | header of `fp4_dense.cu` |
| 1 | 0 | `src/models/qwen4exp/kernels/verify_kernels.cu` | check the constant-bank address table |
| 1 | 1 | `src/models/qwen4exp/kernels/mid_chain.cu` | the persistent mid chain is sm_120: build an 8.9 one or run separate kernels |
| 1 | 2 | `src/prefill/mmq/mmq_common.cuh` | already builds for 8.9 and 12.0 |
| 1 | 1 | `src/models/ernie55/kernels/ops.cu` | line-at-a-time prefetch below 9.0 |
| 1 | 1 | `src/models/hy4flash/kernels/ops.cu` | as above |
| 1 | 0 | `src/models/qwen4exp/kernels/attn_chain_bound.cuh` | as `attn_chain_kernel.cuh` |

## Order of work

1. **Make it configure and compile.** `cmake -S . -B build-ada -G Ninja -DCMAKE_BUILD_TYPE=Release
   -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all -DBUILD_TESTING=ON`, or `ada_build.bat` on Windows. Read the
   first errors in `ada_build.log`; they will name files from the table above. Compile-out-and-trap the sm_90+ paths
   (`#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` … `__trap()`) so the whole tree builds for 8.9 first,
   without caring yet about speed.
2. **Make the runtime predicates refuse the traps** so nothing launches a `__trap()` kernel: the ones to add or
   extend are `fp4_tensor_cores()`, `fp4_cores()`, `fp4_moe_cores()`, `tc_bulk_ok()`, `hc_fused_supported()`,
   `pdl_kernel_ok()`, `dec_gdnf_mode()`, `tile_experts`. Debug a bad launch with `CUDA_LAUNCH_BLOCKING=1` plus
   `compute-sanitizer`.
3. **Prove each fallback with that kernel's own parity test on the 4090** (`ctest -L gpu`), and give every
   Blackwell-frozen hash an Ada value below compute capability 9.0. Expect a first batch of failures that are not
   bugs: 8.9 rounds W8A8 products through fewer bits, and a two-part sum is not a one-part sum.
4. **Run a pack end to end.** A K-quant or IQ pack of Qwen3.8-Flash-Next, `--kv int8`, on a 450 W card. Then the
   quality gate (`basalt-bench --quality`) and the three decode fixtures.

## Honest scope

Step 1 alone is a few dozen files. Steps 2-4 are what separates "compiles" from "runs well": the existing Ada forks
each spent weeks of per-kernel A/B work there (see the prior-art list in [port-notes.md](port-notes.md)). A faster
route to something that *runs today* is to start from
[FahadAlAlawi/basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) or
[Ex3c4Def/basalt_ada@fork_4090](https://github.com/Ex3c4Def/basalt_ada/tree/fork_4090) instead, both MIT.
