# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC  120 (discrete Blackwell), 121 (the integrated Blackwell of a system-on-chip), or
#                   89 in this fork: Ada Lovelace, the RTX 40-series.
#                   It follows CMAKE_CUDA_ARCHITECTURES, which defaults to 121 on Arm64 and 120 elsewhere; an Ada
#                   build names 89 on the command line (ada_build.bat does it for you). The two are
#                   independent: -DCMAKE_CUDA_ARCHITECTURES=120 on Arm64 builds for a discrete card in an Arm machine.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  if(BASALT_ARM64)
    set(CMAKE_CUDA_ARCHITECTURES 121 CACHE STRING "CUDA architectures" FORCE)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
  endif()
endif()

set(BASALT_CUDA_CC "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 120-real / 121a are still 120 / 121
  if(NOT _base MATCHES "^(120|121|89)$" OR (BASALT_CUDA_CC AND NOT _base STREQUAL BASALT_CUDA_CC))
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': basalt builds for one compute capability, 12.0, 12.1, or (this Ada fork) 8.9 (peer-arch kernels are compiled separately)")
  endif()
  set(BASALT_CUDA_CC ${_base})
endforeach()
# the architecture of the targets that use the FP4 / block-scaled tensor-core instructions: prefill_fp4,
# prefill_fp8, prefill_mxfp8, prefill_q8, window_gemm and their parity programs. Those instructions exist only on
# 12.0 and 12.1, so these libraries compile for the "a" variant of a Blackwell capability in every build - an Ada
# build compiles them unchanged and must never launch them, which is what the runtime predicates
# (fp4_tensor_cores, tc_bulk_ok, hc_fused_supported, pdl_kernel_ok) are for. Building them for sm_89 instead is not
# a fallback: the instructions simply do not exist there, and ptxas stops at cvt.e2m1x2.f32, cvt.bf16x2.e4m3x2,
# cp.async.bulk and mma with block scale.
if(BASALT_CUDA_CC STREQUAL "89")
  set(BASALT_CUDA_ARCH_A "120a-real")
else()
  set(BASALT_CUDA_ARCH_A "${BASALT_CUDA_CC}a-real")
endif()
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
