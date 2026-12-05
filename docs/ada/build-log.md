# Ada build log

What the sm_89 build on this tree actually does, run by run. Windows 11 x64, CUDA 13.5.37, MSVC 19.44.35207
(VS 2022 Build Tools 17.14), CMake 4.4, Ninja, one RTX 4090 (24 GB, compute capability 8.9). Configure:
`ada_build.bat`, i.e. `-DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all -DBUILD_TESTING=ON`.

## Run 1 — upstream `0459d66` plus the first CMake changes

Configured cleanly. Built **1181 of 1199 targets**; 18 failed. Basalt needs no new kernels for 96% of the Ada
tree: the integer MMQ prompt path, the IQ/K-quant decode rows, the CPU and RAM tiers, the peer code and the whole
Python server already compile for sm_89, because upstream built them that way for `-DPEER_ADA=ON`.

| Cause | Files |
| --- | --- |
| Blackwell tensor-core libraries compiled for 89 (`cvt.e2m1x2.f32`, `cvt.bf16x2.e4m3x2`, `mma with block scale`, `cp.async.bulk`) | `prefill/fp4_dense.cu`, `prefill/moe_fp4.cu`, `prefill/fp8_gemm.cu`, `prefill/q8_gemm.cu`, `prefill/moe_mxfp8.cu`, `kernels/cuda/window_gemm_f8.cu`, `kernels/cuda/window_gemm_nvfp4.cu`, `tests/kernels/narrow_bf16_parity.cu` |
| `cp.async.bulk.prefetch` (advisory L2 hint) | `qwen4exp/kernels/verify_kernels.cu`, `inkling2/kernels/glue.cu` (x2), `inkling2/kernels/ops.cu` |
| `__cluster_dims__`, `cg::cluster_group`, `cg::this_cluster` | `kernels/cuda/dense_ops.cu`, `qwen4exp/kernels/hc8_gr.cu`, `inkling2/kernels/attn.cu`, `deepseek41/kernels/attn_index.cu` |
| kernels compiled out but still named by host-side launchers | `kernels/cuda/gdn_window.cu` |
| `mbarrier.init` with `.op_restrict` / `.cluster scope` | `qwen4exp/kernels/hc_fused.cu`, `qwen4exp/kernels/hc_fused_a3b.cu` |

## Run 2 — after commit `e8b181a7`

Built **1192 of 1199 targets**; **7 fail**, all of them the sm_90 block-cluster machinery:

| File | What it needs | The move |
| --- | --- | --- |
| `src/kernels/cuda/gdn_window.cu` | `rec_kernel`, `rec_tree32_kernel`, `rec_seg_kernel` are `__cluster_dims__(4,1,1)`. The file hides them behind `#if !DM_REC_NO_CLUSTERS`, but that macro comes from `__CUDA_ARCH__`, which is undefined in the host pass, so the host-side launchers at lines 642-645 and 660-694 name kernels the device pass removed | Define the no-cluster decision from `BASALT_CUDA_CC` (a CMake define, identical in both passes); keep a declaration of every cluster kernel with a `__trap()` body so the launchers compile; move `gates_kernel` and `rec_split_seg_kernel` out of the cluster-only region (neither uses a cluster); make `dec_gdnf_mode()` answer 0 for a pre-sm_90 build so callers take upstream's bit-exact `dec_gdn_rec_split` + `dec_gdn_rec_norm` and `dec_gdn_rec_seg_split`, and refuse `dec_gdn_rec_seg` |
| `src/models/qwen4exp/kernels/hc_fused.cu`, `hc_fused_a3b.cu` | `mbarrier.init` with `.op_restrict` and cluster scope | `hc_fused_supported()` already requires compute major 12, so these kernels are never launched on Ada: compile out the fused read and leave `hc8_gr`'s unfused path as the only one. `hc8_gr.cu` itself needs the next row's fix |
| `src/models/qwen4exp/kernels/hc8_gr.cu` | a cluster of blocks for the hyper-connection read | Either split it into per-block kernels behind a runtime predicate, or write the one persistent sm_89 read the existing Ada forks did. This one is on Flash-Next's hot path, so it cannot just trap |
| `src/kernels/cuda/dense_ops.cu` | `__cluster_dims__(1, 1, GP_S)` in the GDN gating projection | A flat form: one block of 8 warps per 16 tokens, warp q running the cluster form's rank q, partials added in rank order. Same bits, `dense_ops_parity` covers both forms |
| `src/models/inkling2/kernels/attn.cu` | `attn_fused_kernel` with `__cluster_dims__(1, 1, kClusterSplits)` | Upstream already has the split-and-combine form with the same bits; select it below sm_90 |
| `src/models/deepseek41/kernels/attn_index.cu` | `index_key_kernel` with `__cluster_dims__(kKeyBlocks, 1, 1)`, eight blocks a token | Compile it without the cluster attribute and trap; launch a block-a-token kernel beside it that reuses `index_key_row` and `index_key_finish` so the keys keep the cluster form's bits |

## Not yet done

Nothing has run end to end yet: no pack loaded, no `basalt-bench`, no quality gate. Compiling is step one; the
parity tests on the card are step two, and they will be where 8.9's rounding shows up (its e4m3 `mma.sync` aligns
products inside a 14-bit window that also holds the accumulator, so a W8A8 product needs the f16 path instead).

## Test run 1 — the full GPU suite, 203 tests

Run while a serving engine was live on the same card, which is what killed it. See [testing.md](testing.md) before
repeating any of this. Results, with the dense_tc gate compiled in: **132 passed, 78 failed, 15 skipped.**

| Bucket | Tests | What it means |
| --- | --- | --- |
| Passed on Ada | `gdn_parity`, `gdn_chunk_parity`, `gr_parity`, `dec_commit_parity`, `dec_commit_finisher`, `dec_commit_lazy`, `iq_multi_parity`, `sampler_parity`, `sampler_split_parity`, `native_grouped_parity_glue`, `mixed_gu_parity`, `shared_expert_parity`, `pair_snapshot_parity`, `qsa_prompt_attn_parity`, `qsa_topk_active_parity`, `batch_graph_memory_test`, `glm5next_*` | The parts Flash-Next actually runs - the unfused GDN sequence, the hyper-connection read, the commits, the IQ/K-quant decode rows, the sampler, QSA prompt attention - are bitwise right on 8.9 |
| Skipped, as intended | `dense_tc_parity`, `mid_chain_parity`, `mid_chain_hold`, `mid_chain_hold_abort`, `qsa_mid_parity`, `dec_gdn_parity`, `gdn_head_split_parity`, `qwen35_moe_parity_test`, `peer_reassign_test` | Blackwell-only fast paths and the two-card tests |
| My harness, not the port | ~24 tests exiting `0xC0000135`: `hc8_parity`, `prefill_width_test`, `prefill_mmq_kq_test`, `prefill_layout_*`, `pool/cls/hy4_encoder_parity`, `adapter_builtin_test`, `qwen35_split_test`, ... | The wrapper put the toolkit's `bin` on PATH but not `bin\x64`, where `cublas64_13.dll` and `cublasLt64_13.dll` live. Every one of these needs cuBLAS. Fixed in the wrapper |
| Blackwell cubins launched anyway | `window_gemm_parity`, `q8_wide_window_test`, `moe_ffn_parity`, `fp8_gemm_test`, `e4m3_producers_test`, `bf16_chunk_test`, `moe_mxfp8_test`, `fp4_dense_tma_test`, `prefill_fp4_test`, `gemma4_kernels_parity`, `inkling2_dflash2_parity`, `inkling2_prompt_parity`, `narrow_bf16_parity`: "no kernel image is available for execution on the device" | The `120a-real` libraries compiled, as they must, and these tests ask the card to run them. They should skip on a non-Blackwell build instead |
| Ada rounds differently | `ds41_router_parity` (`f4ec7c76f483174c` vs frozen `3634b0999cf64e2a`), `ds41_dspark_parity` (`9c13389dbf259e5f` vs `3be9ade2c87c72d7`), `gqa_window_parity` (hash differs), `gqa_attn_parity`, `ds41_attn_index_parity` | The frozen hashes are Blackwell's bits. The two values this build produced are the same values the published 4090 ports record for the same kernels, which is a useful independent check. They need per-capability hashes |
| Explained by the rerun | `dm_table_put_parity` | Run 1 lost one table entry to a staged pageable copy that landed after a span copy while another engine held the card; the rerun, same seed and binary, said `IDENTICAL`. [testing.md](testing.md) has the sequence |
| Gated since this run | `native_grouped_parity`'s NVFP4 case ("unspecified launch failure"), `dense_kv_k8v5_parity`, `hc_fused_parity`, `kda_*`, `idx_*`, `mla_sparse_parity`, `cell_expand_parity`, `head_transpose_parity`, `expert_sum_parity` | NVFP4's grouped experts trap on Ada because `stream_smem_one()` only asks `cudaFuncSetAttribute` whether the kernel *exists*; it does, with a trap body, so `iq_kernels.cu` now refuses those grids below sm_90 (`nv_stream_ok`). The Blackwell-cubin tests are in `ada-verify.bat`'s skip list; the ones that print "SKIP" and exit non-zero belong there too until CMake skips them by capability |
| Still to explain | `inkling2_kv_int8_parity` | The Inkling decode path falls back on Ada; what its int8 KV check compares against needs reading |

