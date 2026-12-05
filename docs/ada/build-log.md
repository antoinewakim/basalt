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

## Test run 2 — the guarded run, with the pack built: 177 tests, 145 passed, 13 failed, 19 skipped

`ada-verify.bat` with the card to itself (`765-789 MiB used of 24564`, `54.6-55.6 GiB RAM free`, `94.9-95.0 GiB commit
free`), the pack on disk, `--exclude-from-file tools/ada-skip-tests.txt` taking 26 of the 203 `gpu`-labelled tests out.
**93% tests passed, 13 tests failed out of 177 - twice, at 12:06 and again at 12:28, the same 13 both times.**
`dm_table_put_parity`, `native_grouped_parity`, `hc8`'s sibling checks and everything that failed run 1 through the
missing `bin\x64` on PATH now pass.

| Bucket | Tests | What it means |
| --- | --- | --- |
| Frozen Blackwell hashes | `ds41_router_parity`, `ds41_dspark_parity`, `ds41_attn_index_parity`, `gqa_attn_parity`, `gqa_window_parity` | Ada's bits, as in run 1. These need per-capability values |
| cuBLAS chooses per width on Ada | `hc8_parity` (the only failing line is `FAIL: row slices`: sliced vs whole `1.9e-05` against the test's `1e-5`), `prefill_hc_up_mix_test` (the fused path is not bitwise the two steps at any T tried), `prefill_width_test` (plus a `cublasGemmEx f16: cuBLAS status 13`) | `qwen4exp/prefill/gemm.cu` looks for one split-K-1 algorithm valid at every window width so a product's bits do not depend on its width; on Ada it finds none and says so - `prefill gemm: no one algorithm for a 320 x 10240 product at every window width: cublasGemmEx runs every width`. The engine's own numbers stayed inside tolerance (`vs bf16 rel 6.2e-03`, `vs the copy in double rel 1.7e-03`); what fails is the demand for bitwise equality across slicings, which the test comment admits cuBLAS is free to break |
| Inkling, a different model | `inkling2_kernels_parity` (3 sub-checks), `inkling2_experts_parity` (exit `0xc0000409`, which is a trap body being launched), `inkling2_kv_int8_parity` | A gate, not rounding: something on the Inkling path still reaches a kernel this build only has as a trap. Same class as the NVFP4 grid `nv_stream_ok` now refuses |
| To read | `ds41_vision_reserve_test` | 2.50 s, no output captured in the log |

**The bars stay where upstream put them.** Nothing under `tests/` is loosened for this fork: `hc8_parity`'s `1e-5`
sliced-vs-whole check, `prefill_hc_up_mix_test`'s demand for bitwise equality with the two steps, `prefill_width_test`'s
width invariance and the frozen hashes are kept exactly as upstream wrote them and reported as failures with their
reason. A port that edits its own tests stops being comparable with the tree it came from, and these three are the
only place where that comparison is what is actually being measured.

**Bench, twice.** `basalt-bench` started the engine on the pack and the engine loaded it: `loading weights 44.0 / 44.0
GiB done (40-41 s)`, `engine ready in 44-45 s`, with the expected Ada fallbacks in the open - `mid_chain: device not
covered (128 SMs, 101376 B optin smem; need 16, 101376): the unfused kernels run` (that message is `hc_fused_supported()`
answering no for compute major 12, which is the gate, not a failure) and sixteen `fallback: dense_tc projection on
native_mmvq`. Then, both times, the verify window stalled: `ERR verify: timed out at layer 2; device plan: ring 2
published (entries: VRAM 38, peer 0, CPU 22), host flag 2; its GPU waits were released but the GPU did not finish within
5 s`. The second run moved the flags around and it changed nothing - the depth went from a 16384 prefill to the smallest
decode fixture (`conv`), the CPU-tier entries from 22 to 15, and the stall stayed exactly at layer 2. So it is not a
long-context problem and not a depth problem: it is the decode path's second layer, and the host gave the GPU 20 s to
publish that ring, raised every mapped flag it owns to `UINT32_MAX`, called `wait_abort_release()`, and the stream was
still not ready 5 s later (`decode/verify/execution.cpp:283`, `decode/verify/diagnostics.cpp:55-90`). Layer 2 matters
because of the geometry in the pack's own metadata: `full_attention_interval 4` and `attention.compress_ratios` put the
full-attention visits at layers 3, 7, 11 ... and the PLE at layer 1, so layers 0, 1, 2 are the gated-delta-net layers -
layer 2 is the last one the unfused GDN sequence runs before the first attention layer.

**What changed because of it.** The configuration and the bench went back to upstream's defaults, since Ada's whole
argument is that it runs Basalt's paths rather than a configuration of its own: `basalt_config.json` is the
`docs/configuration/examples.md` "One GPU and RAM" shape (`max-context 262144`, `kv int8`, `resident-experts true`,
`vram-reserve-mib 700`), with `expert-cache`, `prefill`, `spec` and `rope-scaling` left at the engine's defaults - YaRN
off at the trained 262,144, `spec` the model's own 8 - and the bench step is now plain
`basalt-bench --model PACK --logs logs/ada-verify/bench`, which sizes `--max-context 16720` itself and adds no engine
flag. The engine log for every bench run is kept from now on: it is where a verify window is described line by line,
and that is what the next read of this needs.

## Run 3 — the same 13 failures, and the engine's own log

The suite reproduced exactly (145 passed, 13 failed, 19 skipped, the same names) and the bench stalled the same way,
`conv (run 1): ERR verify: timed out at layer 2`, this time with `logs/ada-verify/bench/engine.log` kept (538 lines).
The load, in the engine's own words:

```
experts IQ2_XS/IQ4_NL,  layers 0-0: decode device-planned tail + grouped kernels, prefill MMQ, CPU tier dot
experts IQ2_XXS/Q2_0,   layers 1-1: ...
experts IQ2_XS/IQ4_NL,  layers 2-2: ...
slots: 64 slot sessions on CUDA0 (6.94 GiB in all); 19.88 GiB free
expert cache auto: 18.52 GiB free, 700 MiB reserved (+218 MiB draft head, +1004 MiB for what loads after) -> 7668 slots
FileExpertSource: mapped pinned cache complement ready: resident 40.63 GiB, pinned 39.04 GiB in 40 s; registered
  39972 MiB in 39 ranges; ... CUDA registration refused (over the pin budget)
resident RAM mode: 40.63 GiB of experts in RAM (page-locked), 10299 in the GPU cache
serve: RAM 6.72 GiB free          serve: 1063 MiB of VRAM free with everything loaded
checkpoint pool: 30 checkpoints of 112.6 MiB and one for a save, 3491 MiB page-locked
verify: captured the 1..8-token window (upload no error, sync no error)
RAM guard: mapped experts view given back at 2990 MiB free
serve: error: verify: timed out at layer 2 (entries: VRAM 61, peer 0, CPU 19) ...
```

**The pack is not one quant.** The engine names a format per layer: gate/up in IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S, down in
Q2_0 or IQ4_NL. `-IQ3_XXS-` in a GGUF file's name is an average bits-per-weight, not a format, and Basalt keeps what the
GGUF stores. The 26.857 GiB of `IQ4_NL` in the `gguf` section is the PLE n-gram table; the expert section is 144
whole-layer tensors, one per layer and projection.

**The stall sits where the host RAM runs out.** 40.63 GiB of pinned experts + a 3491 MiB page-locked checkpoint pool +
6.94 GiB of session slots against 63.1 GiB, with the load itself reporting `CUDA registration refused (over the pin
budget)` and `RAM 6.72 GiB free` afterwards. During the first request the RAM guard gave the mapped experts view back at
2990 MiB free, and the window timed out at the layer whose plan wanted 19 CPU-tier entries. Every flag the verifier owns
was raised to `UINT32_MAX` and the stream still was not ready 5 s later - which is what a host-side fill that never
arrives looks like, not a kernel parked on a flag. Two upstream tools answer it without inventing anything:
`basalt-probe` measures the machine (GPU and link rates, host read rate, **CPU expert time per worker count**) and
prints the values it suggests, and `--spec 0` - a documented value, drafting off - separates the multi-token verify
graph from the plain decode path. What they report decides between the documented RAM knobs (`ram-reserve-mib`,
`mmap-experts`, `resident-cpu-experts`) and a kernel-side cause.

One oddity kept rather than smoothed over: `mtp: draft head over 106568 tokens` while the pack's `mtp/draft_vocab` holds
106056 ids (40282 base + 65774 added, matching `draft head tiers` exactly). 106568 is 106056 + 512, and the same log
line reports `draft head context rows: 512` - a padded row count rather than a vocabulary mismatch. Noted, not chased.

## Run 4 — the bisect: not RAM, not the window width

`basalt-probe` and a bench with drafting off (`--spec 0`, a documented value) both stalled at the same place:

```
basalt-probe: PCIe probe: 26.8 GB/s host->device -> pcie_frac 0.55 (default 0.55)
basalt-probe: adaptive tier at the given swap count: PROBE end adapt every=1 swaps=96 decay=0.850 moved=0 kept=0 ms=299
basalt-probe: error: conv: ERR verify: timed out at layer 2 (entries: VRAM 61, peer 0, CPU 19) ...
basalt serve: RAM 14.17 GiB free        serve: 566 MiB of VRAM free with everything loaded        (probe)
basalt serve: error: verify: timed out at layer 2 (entries: VRAM 5, peer 0, CPU 5) ...           (--spec 0)
```

That removes the two explanations the load lines suggested. The probe run had **14.17 GiB of host RAM free** and no
`RAM guard` line at all, and the `--spec 0` run asked for a **one-token window** with a plan of 5 VRAM and 5 CPU
entries - ten routed experts, which is the model's `expert_used_count` - and still never published layer 2's ring. So
it is not host-memory starvation and not the width of the verify window; it is the decode path at that layer, every
time, with the graphs captured cleanly (`captured the 1..8-token window, upload no error, sync no error`) and the PCIe
link measured at its expected 26.8 GB/s.

What is left, in the order the CLI's own diagnostics will separate them. The engine log's first lines say
`experts IQ2_XS/IQ4_NL, layers 2-2: decode device-planned tail + grouped kernels, prefill MMQ, **CPU tier dot**`, and
the pack's geometry puts the PLE at layer **1** (`qwen4exp.ple.layers: [1]`) with the stall at layer **2** - the layer
that consumes what layer 1's n-gram reads produce. `--ple-io` defaults to `direct`: 4 KiB SSD reads with up to 256 of
them in flight and the table kept out of the engine's memory. So the ladder is `--no-pool` (the GPU-only floor: no CPU
expert pool), then `--no-pool --no-capture --stage-timing` (layers run directly rather than as graphs), then
`--gpu-stages` (time each layer's three graphs and print), then `--ple-io ram` (the n-gram table locked in RAM instead
of read from the file). Each one is a documented measurement flag, and between them they separate the CPU expert pool,
graph replay, and the PLE table reads without changing anything the engine actually runs on.

