cmake_minimum_required(VERSION 3.20)
project(NeuroMindsLLM LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
set(NM_LLAMA_SOURCE "" CACHE PATH "Patched pinned llama.cpp source")
set(NM_LLVM_BIN "" CACHE PATH "Directory with matching MLIR/LLVM tools")
if(NOT EXISTS "${NM_LLAMA_SOURCE}/src/llama-graph.cpp")
  message(FATAL_ERROR "Prepare the pinned llama.cpp checkout with tools/llm_assets.py")
endif()
if(NM_LLVM_BIN)
  set(NM_LLVM_SEARCH HINTS "${NM_LLVM_BIN}" NO_DEFAULT_PATH)
endif()
foreach(tool NM_MLIR_OPT NM_MLIR_TRANSLATE NM_LLC)
  unset(${tool} CACHE)
endforeach()
find_program(NM_MLIR_OPT NAMES mlir-opt mlir-opt-22 mlir-opt-21 mlir-opt-20 ${NM_LLVM_SEARCH} REQUIRED)
find_program(NM_MLIR_TRANSLATE NAMES mlir-translate mlir-translate-22 mlir-translate-21 mlir-translate-20 ${NM_LLVM_SEARCH} REQUIRED)
find_program(NM_LLC NAMES llc llc-22 llc-21 llc-20 ${NM_LLVM_SEARCH} REQUIRED)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_WEBUI OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
# Explicit ISA baselines make calibration reproducible and keep every compiled
# path executable on the corresponding target. CMAKE_SYSTEM_PROCESSOR describes
# the target (not the build host when cross-compiling).
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "NeuroMinds native inference requires Linux")
endif()
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" NM_TARGET_PROCESSOR)
if(NM_TARGET_PROCESSOR MATCHES "^(x86_64|amd64)$")
  set(NM_CPU_PROFILE "xeon-avx2")
  set(NM_TARGET_TRIPLE "x86_64-unknown-linux-gnu")
  set(NM_LLC_FEATURES "+avx2,+fma")
  set(NM_X86_ISA ON)
elseif(NM_TARGET_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set(NM_CPU_PROFILE "armv8-neon")
  set(NM_TARGET_TRIPLE "aarch64-unknown-linux-gnu")
  set(NM_LLC_FEATURES "+neon")
  set(NM_X86_ISA OFF)
  # armv8-a provides portable FP/Advanced SIMD. No mandatory dotprod, i8mm,
  # SVE or SME: those extensions are not available on all edge ARM CPUs.
  set(GGML_CPU_ARM_ARCH "armv8-a" CACHE STRING "" FORCE)
else()
  message(FATAL_ERROR "Unsupported CPU target: ${CMAKE_SYSTEM_PROCESSOR}; use x86-64 or AArch64")
endif()
message(STATUS "NeuroMinds CPU profile: ${NM_CPU_PROFILE}")
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
set(GGML_AVX2 ${NM_X86_ISA} CACHE BOOL "" FORCE)
set(GGML_FMA ${NM_X86_ISA} CACHE BOOL "" FORCE)
set(GGML_F16C ${NM_X86_ISA} CACHE BOOL "" FORCE)
set(GGML_AVX512 OFF CACHE BOOL "" FORCE)
set(GGML_AVX_VNNI OFF CACHE BOOL "" FORCE)
set(GGML_AVX512_VBMI OFF CACHE BOOL "" FORCE)
set(GGML_AVX512_VNNI OFF CACHE BOOL "" FORCE)
set(GGML_AVX512_BF16 OFF CACHE BOOL "" FORCE)
set(GGML_AMX_TILE OFF CACHE BOOL "" FORCE)
set(GGML_AMX_INT8 OFF CACHE BOOL "" FORCE)
set(GGML_AMX_BF16 OFF CACHE BOOL "" FORCE)
set(GGML_BMI2 ${NM_X86_ISA} CACHE BOOL "" FORCE)
add_subdirectory("${NM_LLAMA_SOURCE}" upstream EXCLUDE_FROM_ALL)

set(NM_KERNEL_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/kernels.o")
add_custom_command(OUTPUT "${NM_KERNEL_OBJECT}"
  COMMAND "${NM_MLIR_OPT}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels.mlir"
    --convert-vector-to-llvm --convert-scf-to-cf --expand-strided-metadata
    --finalize-memref-to-llvm --convert-arith-to-llvm --convert-index-to-llvm
    --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts
    -o "${CMAKE_CURRENT_BINARY_DIR}/kernels.llvm.mlir"
  COMMAND "${NM_MLIR_TRANSLATE}" --mlir-to-llvmir "${CMAKE_CURRENT_BINARY_DIR}/kernels.llvm.mlir"
    -o "${CMAKE_CURRENT_BINARY_DIR}/kernels.ll"
  COMMAND "${NM_LLC}" -O=3 "-mtriple=${NM_TARGET_TRIPLE}" "-mattr=${NM_LLC_FEATURES}" -filetype=obj -relocation-model=pic
    "${CMAKE_CURRENT_BINARY_DIR}/kernels.ll" -o "${NM_KERNEL_OBJECT}"
  DEPENDS kernels.mlir VERBATIM)
set_source_files_properties("${NM_KERNEL_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(nm_llm_runtime STATIC inspector.cpp multi.cpp weight_variants.cpp "${NM_KERNEL_OBJECT}")
target_include_directories(nm_llm_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${NM_LLAMA_SOURCE}/ggml/src")
target_link_libraries(nm_llm_runtime PUBLIC ggml ggml-cpu Threads::Threads)
target_compile_options(nm_llm_runtime PRIVATE -Wall -Wextra -Wpedantic)
# The interpreter and generated MLIR guards must use the same non-contracted
# affine operations at exact empirical error-budget boundaries.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nm_llm_runtime PRIVATE -ffp-contract=off)
endif()
# Optional calibration-specific policy specialization (normal builds unchanged).
set(NM_COMPILED_POLICY_FILE "" CACHE FILEPATH "Frozen multi-policy.txt to compile ahead of time")
if(NM_COMPILED_POLICY_FILE)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(NM_GENERATED_POLICY "${CMAKE_CURRENT_BINARY_DIR}/generated_policy.hpp")
  set(NM_GENERATED_MLIR "${CMAKE_CURRENT_BINARY_DIR}/generated_guards.mlir")
  set(NM_GENERATED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/generated_guards.o")
  add_custom_command(OUTPUT "${NM_GENERATED_POLICY}" "${NM_GENERATED_MLIR}"
                            "${CMAKE_CURRENT_BINARY_DIR}/compiled_policy.json"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../tools/compile_policy.py"
            "${NM_COMPILED_POLICY_FILE}" --output "${NM_GENERATED_POLICY}"
            --manifest "${CMAKE_CURRENT_BINARY_DIR}/compiled_policy.json" --mlir-output "${NM_GENERATED_MLIR}"
    DEPENDS "${NM_COMPILED_POLICY_FILE}" "${CMAKE_CURRENT_SOURCE_DIR}/../tools/compile_policy.py"
    VERBATIM)
  if(NOT DEFINED NM_TARGET_TRIPLE)
    set(NM_TARGET_TRIPLE "x86_64-unknown-linux-gnu")
    set(NM_LLC_FEATURES "+avx2,+fma")
  endif()
  add_custom_command(OUTPUT "${NM_GENERATED_OBJECT}"
    COMMAND "${NM_MLIR_OPT}" "${NM_GENERATED_MLIR}" --canonicalize --cse --convert-arith-to-llvm
      --convert-func-to-llvm --reconcile-unrealized-casts -o "${CMAKE_CURRENT_BINARY_DIR}/generated_guards.llvm.mlir"
    COMMAND "${NM_MLIR_TRANSLATE}" --mlir-to-llvmir "${CMAKE_CURRENT_BINARY_DIR}/generated_guards.llvm.mlir"
      -o "${CMAKE_CURRENT_BINARY_DIR}/generated_guards.ll"
    COMMAND "${NM_LLC}" -O=3 "-mtriple=${NM_TARGET_TRIPLE}" "-mattr=${NM_LLC_FEATURES}"
      -filetype=obj -relocation-model=pic "${CMAKE_CURRENT_BINARY_DIR}/generated_guards.ll" -o "${NM_GENERATED_OBJECT}"
    DEPENDS "${NM_GENERATED_MLIR}" VERBATIM)
  set_source_files_properties("${NM_GENERATED_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  target_sources(nm_llm_runtime PRIVATE "${NM_GENERATED_POLICY}" "${NM_GENERATED_OBJECT}")
  target_include_directories(nm_llm_runtime PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(nm_llm_runtime PRIVATE NM_COMPILED_POLICY=1 NM_COMPILED_MLIR_GUARD=1)
endif()

target_link_libraries(llama PRIVATE nm_llm_runtime)
add_executable(nm-llm runner.cpp)
target_link_libraries(nm-llm PRIVATE llama nm_llm_runtime)
set_target_properties(nm-llm PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")

# Optional targeted stock GEMV-bridge verification against the pinned GGML CPU backend.
if(NM_X86_ISA)
  add_executable(nm-stock-gemv-test EXCLUDE_FROM_ALL ../tests/stock_gemv_test.cpp)
  target_link_libraries(nm-stock-gemv-test PRIVATE ggml ggml-cpu)
  set_target_properties(nm-stock-gemv-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
  add_executable(nm-stock-runtime-test EXCLUDE_FROM_ALL ../tests/stock_runtime_test.cpp)
  target_link_libraries(nm-stock-runtime-test PRIVATE nm_llm_runtime)
  set_target_properties(nm-stock-runtime-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
endif()
