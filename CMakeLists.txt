cmake_minimum_required(VERSION 3.24)

project(ninfer-2070 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CheckToolchain)
ninfer_check_toolchain()

option(NINFER_FORCE_CUDA "Build CUDA targets even if preflight warned" OFF)
option(NINFER_BUILD_CUDA "Build CUDA kernels/bench" ON)
option(NINFER_WITH_LLAMA_ADAPTER "Build test-only llama.cpp MMVQ/MMQ adapter" ON)
set(NINFER_LLAMA_ROOT "" CACHE PATH "Optional llama.cpp tree at rev 3057bb66 (adapter)")
set(NINFER_GGUF "" CACHE FILEPATH "Optional path to Qwen2.5-Coder-7B Q5_K_M GGUF for contract test")

if(NINFER_BUILD_CUDA AND (NINFER_CUDA_AVAILABLE OR NINFER_FORCE_CUDA))
  if(NINFER_NVCC)
    set(CMAKE_CUDA_COMPILER "${NINFER_NVCC}" CACHE FILEPATH "" FORCE)
  endif()
  if(CUDAToolkit_ROOT)
    set(ENV{CUDA_HOME} "${CUDAToolkit_ROOT}")
    list(APPEND CMAKE_PREFIX_PATH "${CUDAToolkit_ROOT}")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_ARCHITECTURES 75)
  find_package(CUDAToolkit REQUIRED)
  set(NINFER_HAVE_CUDA TRUE)
else()
  set(NINFER_HAVE_CUDA FALSE)
  message(WARNING "Building CPU-only targets. CUDA bench disabled.")
endif()

add_library(ninfer_cpu
  src/gguf_reader.cpp
  src/reference_quants.cpp
)
target_include_directories(ninfer_cpu PUBLIC include)
target_compile_options(ninfer_cpu PRIVATE -Wall -Wextra -O3)

add_executable(ninfer_gguf_inspect src/gguf_inspect_main.cpp)
target_link_libraries(ninfer_gguf_inspect PRIVATE ninfer_cpu)

add_executable(ninfer_quant_oracle_test tests/quant_oracle_test.cpp)
target_link_libraries(ninfer_quant_oracle_test PRIVATE ninfer_cpu)

add_executable(ninfer_metrics_gate_test tests/metrics_gate_test.cpp)
target_link_libraries(ninfer_metrics_gate_test PRIVATE ninfer_cpu)

add_executable(ninfer_timing_stats_test tests/timing_stats_test.cpp)
target_include_directories(ninfer_timing_stats_test PRIVATE include)

if(NINFER_HAVE_CUDA)
  add_library(ninfer_cuda cuda/kernels.cu)
  target_include_directories(ninfer_cuda PUBLIC include)
  target_include_directories(ninfer_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
  target_link_libraries(ninfer_cuda PUBLIC CUDA::cudart CUDA::cublas)
  set_target_properties(ninfer_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  target_compile_options(ninfer_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
  )

  add_executable(ninfer_bench src/bench_main.cu)
  target_include_directories(ninfer_bench PRIVATE include ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
  target_link_libraries(ninfer_bench PRIVATE ninfer_cpu ninfer_cuda CUDA::cudart)
  set_target_properties(ninfer_bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  target_compile_options(ninfer_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
  )

  # A4: KV-pager microbench (hot VRAM + warm pinned RAM). Not a full runtime.
  add_executable(ninfer_kv_pager_bench src/kv_pager_bench.cu)
  target_include_directories(ninfer_kv_pager_bench PRIVATE include)
  target_link_libraries(ninfer_kv_pager_bench PRIVATE CUDA::cudart)
  set_target_properties(ninfer_kv_pager_bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  target_compile_options(ninfer_kv_pager_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
  )
endif()

if(NINFER_WITH_LLAMA_ADAPTER AND NINFER_HAVE_CUDA)
  set(_llama_bin "${NINFER_LLAMA_ROOT}/build/bin")
  if(EXISTS "${_llama_bin}/libggml.so" AND EXISTS "${NINFER_LLAMA_ROOT}/ggml/include/ggml.h")
    add_executable(ninfer_llama_adapter src/llama_mm_adapter.cpp)
    target_include_directories(ninfer_llama_adapter PRIVATE
      include
      "${NINFER_LLAMA_ROOT}/ggml/include"
    )
    target_link_directories(ninfer_llama_adapter PRIVATE "${_llama_bin}")
    target_link_libraries(ninfer_llama_adapter PRIVATE
      ninfer_cpu
      ggml ggml-base ggml-cpu ggml-cuda
      CUDA::cudart CUDA::cublas
    )
    # ggml-cuda needs libcublas from the toolkit; keep both RPATHs for uninstalled runs.
    set(_cuda_lib64 "")
    if(CUDAToolkit_ROOT AND EXISTS "${CUDAToolkit_ROOT}/lib64")
      set(_cuda_lib64 "${CUDAToolkit_ROOT}/lib64")
    elseif(DEFINED ENV{CUDA_HOME} AND EXISTS "$ENV{CUDA_HOME}/lib64")
      set(_cuda_lib64 "$ENV{CUDA_HOME}/lib64")
    endif()
    set_target_properties(ninfer_llama_adapter PROPERTIES
      BUILD_RPATH "${_llama_bin};${_cuda_lib64}"
      INSTALL_RPATH "${_llama_bin};${_cuda_lib64}"
      BUILD_RPATH_USE_ORIGIN TRUE
    )
    message(STATUS "NInfer llama adapter: ON (${NINFER_LLAMA_ROOT})")
  else()
    message(WARNING "NInfer llama adapter skipped: missing libs/headers under ${NINFER_LLAMA_ROOT}")
  endif()
endif()

enable_testing()
add_test(NAME quant_oracle COMMAND ninfer_quant_oracle_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME metrics_gate COMMAND ninfer_metrics_gate_test)
add_test(NAME timing_stats COMMAND ninfer_timing_stats_test)
if(NINFER_GGUF)
  add_test(NAME gguf_contract COMMAND ninfer_gguf_inspect --path "${NINFER_GGUF}")
elseif(DEFINED ENV{NINFER_GGUF} AND NOT "$ENV{NINFER_GGUF}" STREQUAL "")
  add_test(NAME gguf_contract COMMAND ninfer_gguf_inspect --path "$ENV{NINFER_GGUF}")
endif()
if(NINFER_HAVE_CUDA)
  add_test(NAME bench_quick COMMAND ninfer_bench --quick)
endif()
if(TARGET ninfer_llama_adapter)
  add_test(NAME llama_adapter_quick COMMAND ninfer_llama_adapter --quick)
  if(CUDAToolkit_ROOT AND EXISTS "${CUDAToolkit_ROOT}/lib64")
    set_tests_properties(llama_adapter_quick PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${CUDAToolkit_ROOT}/lib64:$ENV{LD_LIBRARY_PATH}")
  endif()
endif()

message(STATUS "NInfer CUDA enabled: ${NINFER_HAVE_CUDA}")
