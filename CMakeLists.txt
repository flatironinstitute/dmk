cmake_minimum_required(VERSION 3.28)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION.txt" DMK_VERSION)
string(STRIP "${DMK_VERSION}" DMK_VERSION)

# On glibc >= 2.34, libpthread is merged into libc. Force -pthread compiler flag
# rather than a full-path library, so CMake does not cache /lib64/libpthread.so.
set(THREADS_PREFER_PTHREAD_FLAG ON)

project(dmk VERSION ${DMK_VERSION} LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(DMK_GIT_COMMIT "unknown")
set(DMK_GIT_DESCRIBE "unknown")
find_package(Git QUIET)
if (Git_FOUND AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE dmk_commit)
  execute_process(COMMAND ${GIT_EXECUTABLE} describe --tags --always --dirty
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE dmk_describe)
  execute_process(COMMAND ${GIT_EXECUTABLE} describe --tags --exact-match
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE dmk_tag RESULT_VARIABLE dmk_tagged)
  if (dmk_commit)
    set(DMK_GIT_COMMIT "${dmk_commit}")
  endif()
  if (dmk_describe)
    set(DMK_GIT_DESCRIBE "${dmk_describe}")
  endif()
  if (dmk_tagged EQUAL 0 AND NOT dmk_tag STREQUAL "v${PROJECT_VERSION}")
    message(WARNING "git tag ${dmk_tag} disagrees with project version v${PROJECT_VERSION}")
  endif()
endif()

set(DMK_GENERATED_INCLUDE_DIR ${CMAKE_CURRENT_BINARY_DIR}/include)
configure_file(include/dmk/version.h.in ${DMK_GENERATED_INCLUDE_DIR}/dmk/version.h @ONLY)

option(DMK_BUILD_TESTS "Build tests" OFF)
option(DMK_BUILD_EXAMPLES "Build examples" ON)
option(DMK_INSTRUMENT "Instrument the code" OFF)
option(DMK_BUILD_PVFMM "Build PVFMM for comparison. Useless without DMK_BUILD_EXAMPLES" OFF)
option(DMK_HAVE_MPI "Use MPI for parallelism" ON)

option(DMK_HAVE_OPENMP "Use OpenMP for parallelism" ON)
option(DMK_USE_JIT "Use JIT compilation where supported (requires LLVM)" OFF)
option(DMK_GPU_OFFLOAD "Enable GPU offloading" OFF)
set(DMK_GPU_BACKEND "CUDA" CACHE STRING "GPU backend")
set_property(CACHE DMK_GPU_BACKEND PROPERTY STRINGS CUDA HIP)
if (DMK_GPU_OFFLOAD AND NOT DMK_GPU_BACKEND MATCHES "^(CUDA|HIP)$")
  message(FATAL_ERROR "Unknown DMK_GPU_BACKEND '${DMK_GPU_BACKEND}'. Expected CUDA or HIP.")
endif()

if (CMAKE_CXX_COMPILER_ID MATCHES "Intel")
  set(DMK_VECLIB_DEFINE "SCTL_HAVE_SVML")
else()
  set(DMK_VECLIB_DEFINE "")
endif()

# Disable google tests and HDF5 for NDA
set(Build_Tests OFF CACHE BOOL "" FORCE)
set(HDF5Support OFF CACHE BOOL "" FORCE)

# A Morton code holds DIM*(MAX_DEPTH+1) bits, so at 20 it still fits a 64-bit word for both
# DIM=2 and DIM=3. That makes MortonCode::IntKeyIsExact true, which is what lets omp_par::sort
# and the GPU tree's local_sort reach their radix paths instead of a comparison sort. Depth 20 is
# far past anything DMK can use: coordinates carry only eps_machine*2^d of relative accuracy, so
# double at eps=1e-12 supports about depth 12 and float much less (see
# DMKPtTree::warn_if_too_deep).
set(DMK_CXX_FLAGS "-DSCTL_MAX_DEPTH=20")
if (DMK_VECLIB_DEFINE)
  list(APPEND DMK_CXX_FLAGS "-D${DMK_VECLIB_DEFINE}")
endif()
# SCTL requires this from GCC 14 on AArch64: supposedly its early register allocator can give two live vector values one
# register, which breaks Vec. The flag exists only on AArch64, and GCC before 14 rejects it.
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-mearly-ra=none DMK_CXX_HAS_EARLY_RA_NONE)
  if (DMK_CXX_HAS_EARLY_RA_NONE)
    list(APPEND DMK_CXX_FLAGS "$<$<COMPILE_LANGUAGE:CXX>:-mearly-ra=none>")
  endif()
endif()
if (DMK_BUILD_TESTS)
  set(DMK_TEST_SRC src/doctest.cpp)
else()
  set(DMK_TEST_SRC)
  list(APPEND DMK_CXX_FLAGS "-DDOCTEST_CONFIG_DISABLE")
endif()

if (DMK_INSTRUMENT)
  list(APPEND DMK_CXX_FLAGS "-DSCTL_PROFILE=5" "-DDMK_INSTRUMENT")
endif()

set(DMK_INCLUDES
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/extern/SCTL/include
  ${DMK_GENERATED_INCLUDE_DIR}
)

# Vendored dependencies are archived into libdmk.a and linked into libdmk.so, so they must be built
# static and PIC. Normal variables, so a cached BUILD_SHARED_LIBS cannot override them.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory(extern/spdlog EXCLUDE_FROM_ALL)
add_subdirectory(extern/doctest EXCLUDE_FROM_ALL)

set(DMK_GPU_TARGET "")
set(DMK_GPU_ESP OFF)
if (DMK_GPU_OFFLOAD)
  set(DMK_JIT_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
  # Root that embedded JIT source keys are relative to; feeds both the embed script and
  # DMK_JIT_SOURCE_DIR, which have to agree.
  set(DMK_JIT_EMBED_ROOT "${PROJECT_SOURCE_DIR}/src/gpu")
  configure_file(
    ${PROJECT_SOURCE_DIR}/src/gpu/jit/dmk_jit_config.hpp.in
    ${DMK_JIT_GENERATED_INCLUDE_DIR}/dmk_jit_config.hpp
    @ONLY
  )

  file(GLOB DMK_JIT_CU_SOURCES CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/gpu/*/jit_sources/*.cu")
  file(GLOB DMK_JIT_HEADER_FILES CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/include/dmk/gpu/*_kernelargs.hpp")
  if (DMK_GPU_BACKEND STREQUAL "CUDA")
    set(DMK_GPU_ESP ON)
  else()
    list(FILTER DMK_JIT_CU_SOURCES EXCLUDE REGEX "/esp/jit_sources/")
    list(FILTER DMK_JIT_HEADER_FILES EXCLUDE REGEX "/esp_[^/]*_kernelargs[.]hpp$")
  endif()
  # Device-only headers a JIT source may include that are not kernel-arg structs.
  list(APPEND DMK_JIT_HEADER_FILES "${PROJECT_SOURCE_DIR}/include/dmk/gpu/bessel_device.hpp")
  list(APPEND DMK_JIT_HEADER_FILES "${PROJECT_SOURCE_DIR}/include/dmk/gpu/poly_evaluators_device.hpp")
  set(DMK_JIT_EMBED_HEADERS "")
  foreach(hfile ${DMK_JIT_HEADER_FILES})
    get_filename_component(hname "${hfile}" NAME)
    list(APPEND DMK_JIT_EMBED_HEADERS "dmk/gpu/${hname}=${hfile}")
  endforeach()
  set(DMK_JIT_EMBEDDED_SOURCES "${DMK_JIT_GENERATED_INCLUDE_DIR}/dmk_jit_embedded_sources.cpp")

  string(REPLACE ";" "|" DMK_JIT_CU_SOURCES_ARG "${DMK_JIT_CU_SOURCES}")
  string(REPLACE ";" "|" DMK_JIT_EMBED_HEADERS_ARG "${DMK_JIT_EMBED_HEADERS}")

  add_custom_command(
    OUTPUT ${DMK_JIT_EMBEDDED_SOURCES}
    COMMAND ${CMAKE_COMMAND}
      -DEMBED_OUTPUT=${DMK_JIT_EMBEDDED_SOURCES}
      -DEMBED_CU=${DMK_JIT_CU_SOURCES_ARG}
      -DEMBED_HEADERS=${DMK_JIT_EMBED_HEADERS_ARG}
      -DEMBED_ROOT=${DMK_JIT_EMBED_ROOT}
      -P ${PROJECT_SOURCE_DIR}/cmake/embed_jit_sources.cmake
    DEPENDS ${DMK_JIT_CU_SOURCES} ${DMK_JIT_HEADER_FILES}
      ${PROJECT_SOURCE_DIR}/cmake/embed_jit_sources.cmake
    VERBATIM
  )

  # Both compilers consume the embedded sources as strings from host C++.
  add_library(dmk_jit_compiler OBJECT
    ${DMK_JIT_EMBEDDED_SOURCES}
    src/gpu/jit/jit_compiler_common.cpp
    src/gpu/jit/jit_source_utils.cpp
  )
  target_include_directories(dmk_jit_compiler
    PUBLIC ${PROJECT_SOURCE_DIR}/src
    PRIVATE ${DMK_INCLUDES} ${DMK_JIT_GENERATED_INCLUDE_DIR}
  )
  target_link_libraries(dmk_jit_compiler PRIVATE spdlog::spdlog_header_only)

  # Keep module loading and launching separate from offline compilation.
  add_library(dmk_jit_kernel OBJECT)
  target_include_directories(dmk_jit_kernel PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)

  # Shared by the host solver and device sources.
  add_library(dmk_gpu_backend INTERFACE)
  target_include_directories(dmk_gpu_backend INTERFACE ${PROJECT_SOURCE_DIR}/src)
  target_compile_definitions(dmk_gpu_backend INTERFACE DMK_GPU_OFFLOAD)
  if (DMK_GPU_BACKEND STREQUAL "HIP")
    set(HIP_PLATFORM amd)
    set(CMAKE_HIP_PLATFORM amd)
    # HIP Clang can otherwise select the system libstdc++ even when a newer GCC
    # is loaded. Match the host compiler before CMake probes HIP's link paths.
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT DEFINED CMAKE_HIP_FLAGS
        AND NOT "$ENV{HIPFLAGS} ${CMAKE_HIP_FLAGS_INIT}" MATCHES "--gcc-")
      execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-libgcc-file-name
        OUTPUT_VARIABLE dmk_libgcc OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
      get_filename_component(dmk_gcc_dir "${dmk_libgcc}" DIRECTORY)
      string(APPEND CMAKE_HIP_FLAGS_INIT " --gcc-install-dir=${dmk_gcc_dir}")
    endif()
    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_EXTENSIONS OFF)
    # Share the ROCm prefixes with nested lookups, including rocThrust's find_dependency(rocprim).
    list(APPEND CMAKE_PREFIX_PATH $ENV{ROCM_PATH} ${CMAKE_HIP_COMPILER_ROCM_ROOT} /opt/rocm)
    find_package(hip CONFIG REQUIRED)
    find_package(hiprtc CONFIG REQUIRED)
    find_package(rocthrust CONFIG REQUIRED)
    find_package(hipcub CONFIG REQUIRED)
    set(DMK_GPU_TARGET hip::host)
    set(DMK_GPU_JIT_TARGETS hiprtc::hiprtc)
    target_compile_definitions(dmk_gpu_backend INTERFACE DMK_GPU_BACKEND_HIP)
    target_sources(dmk_jit_compiler PRIVATE src/gpu/jit/jit_compiler_hiprtc.cpp)
    target_link_libraries(dmk_jit_compiler PUBLIC hiprtc::hiprtc)
    target_sources(dmk_jit_kernel PRIVATE src/gpu/jit/jit_kernel_hip.cpp src/gpu/launchers_hip.cpp)

    # ROCTx is optional and packaged separately from the HIP runtime.
    find_path(DMK_ROCTX_INCLUDE_DIR rocprofiler-sdk-roctx/roctx.h)
    find_library(DMK_ROCTX_LIBRARY rocprofiler-sdk-roctx PATH_SUFFIXES lib64)
    if (DMK_ROCTX_INCLUDE_DIR AND DMK_ROCTX_LIBRARY)
      target_compile_definitions(dmk_gpu_backend INTERFACE DMK_HAVE_ROCTX)
      target_include_directories(dmk_gpu_backend INTERFACE ${DMK_ROCTX_INCLUDE_DIR})
      list(APPEND DMK_GPU_TARGET ${DMK_ROCTX_LIBRARY})
    endif()

    if (DMK_HAVE_OPENMP)
      get_filename_component(DMK_HIP_BIN_DIR "${CMAKE_HIP_COMPILER}" DIRECTORY)
      find_library(OpenMP_omp_LIBRARY NAMES omp HINTS "${DMK_HIP_BIN_DIR}/../lib"
        "${CMAKE_HIP_COMPILER_ROCM_ROOT}/llvm/lib" REQUIRED)
      set(OpenMP_C_LIB_NAMES omp)
      set(OpenMP_CXX_LIB_NAMES omp)
    endif()
  else()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    find_package(CUDAToolkit REQUIRED)
    set(DMK_GPU_TARGET CUDA::cudart)
    set(DMK_GPU_JIT_TARGETS CUDA::cuda_driver CUDA::nvrtc)
    target_compile_definitions(dmk_gpu_backend INTERFACE DMK_GPU_ESP)
    target_sources(dmk_jit_compiler PRIVATE src/gpu/jit/jit_compiler_nvrtc.cpp)
    target_link_libraries(dmk_jit_compiler PUBLIC CUDA::nvrtc)
    target_sources(dmk_jit_kernel PRIVATE src/gpu/jit/jit_kernel_cuda.cpp src/gpu/launchers_cuda.cpp)
    target_link_libraries(dmk_jit_kernel PUBLIC CUDA::cuda_driver)

    # CUDA::nvtx3 exists even when the headers do not, and some SDK packages (Yggdrasil's) omit them.
    find_path(DMK_NVTX3_INCLUDE_DIR nvtx3/nvToolsExt.h PATHS ${CUDAToolkit_INCLUDE_DIRS} NO_DEFAULT_PATH)
    if (DMK_NVTX3_INCLUDE_DIR)
      list(APPEND DMK_GPU_TARGET CUDA::nvtx3)
      target_compile_definitions(dmk_gpu_backend INTERFACE DMK_HAVE_NVTX)
    endif()
  endif()
  target_link_libraries(dmk_gpu_backend INTERFACE ${DMK_GPU_TARGET})
  target_link_libraries(dmk_jit_kernel PUBLIC dmk_gpu_backend)
endif()

set(DMK_OPENMP_TARGET "")
if (DMK_HAVE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS C CXX)
  if (DMK_GPU_OFFLOAD AND DMK_GPU_BACKEND STREQUAL "HIP")
    # HIP Clang emits __kmpc_* calls. A GCC consumer's OpenMP target may select libgomp.
    set(DMK_OPENMP_TARGET $<BUILD_INTERFACE:OpenMP::OpenMP_CXX> $<INSTALL_INTERFACE:${OpenMP_omp_LIBRARY}>)
  else()
    set(DMK_OPENMP_TARGET OpenMP::OpenMP_CXX)
  endif()
  list(APPEND DMK_CXX_FLAGS "-DDMK_HAVE_OPENMP")
  set(OpenMPSupport ON CACHE BOOL "" FORCE) # extern/nda's own option name
  set(FINUFFT_USE_OPENMP ON CACHE BOOL "" FORCE)
else()
  set(OpenMPSupport OFF CACHE BOOL "" FORCE)
  set(FINUFFT_USE_OPENMP OFF CACHE BOOL "" FORCE)
endif()

set(DMK_MPI_TARGET "")
if (DMK_HAVE_MPI)
  find_package(MPI REQUIRED)
  set(DMK_MPI_TARGET MPI::MPI_CXX)
  list(APPEND DMK_CXX_FLAGS "-DSCTL_HAVE_MPI" "-DDMK_HAVE_MPI")
  set(MPISupport ON CACHE BOOL "" FORCE)
else()
  set(MPISupport OFF CACHE BOOL "" FORCE)
endif()

if (DMK_GPU_OFFLOAD)
  target_link_libraries(dmk_jit_compiler PRIVATE ${DMK_OPENMP_TARGET} ${DMK_MPI_TARGET})
  target_compile_options(dmk_jit_compiler PRIVATE ${DMK_CXX_FLAGS})
endif()

find_package(BLAS REQUIRED)

if (DMK_BUILD_PVFMM)
  include(FetchContent)
  FetchContent_Declare(
    pvfmm_lib
    GIT_REPOSITORY https://github.com/dmalhotra/pvfmm.git
    GIT_TAG develop
    EXCLUDE_FROM_ALL
  )
  FetchContent_MakeAvailable(pvfmm_lib)
endif()

include(FetchContent)
set(FINUFFT_USE_DUCC0 ON CACHE BOOL "" FORCE)
set(DMK_GPU_ESP_TARGET "")
set(DMK_GPU_ESP_INTERFACE "")
set(FINUFFT_USE_CUDA ${DMK_GPU_ESP} CACHE BOOL "" FORCE)
if (DMK_GPU_ESP)
  # Kept off dmk_internal: that feeds generate_aot_kernels, which must not pull cufinufft.
  set(DMK_GPU_ESP_TARGET finufft::cufinufft CUDA::cufft)
  # What a consumer of libdmk.a must name itself; cufinufft is archived in (see DMK_BUNDLE_TARGETS).
  set(DMK_GPU_ESP_INTERFACE CUDA::cufft)
endif()
FetchContent_Declare(
  finufft
  GIT_REPOSITORY https://github.com/flatironinstitute/finufft.git
  GIT_TAG v2.5.1
  EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(finufft)
if (DMK_GPU_ESP)
  # finufft builds cufinufft with CUDA_SEPARABLE_COMPILATION, leaving undefined
  # __cudaRegisterLinkedBinary_* stubs that only an nvlink step supplies. libdmk links as CXX and
  # libdmk.a is a plain archive, so neither would run it -- resolve them into cufinufft's own archive.
  set_property(TARGET cufinufft PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()
set(DMK_ESP_TARGET finufft::finufft ducc0)
set(DMK_ESP_SRC src/esp.cpp)

FetchContent_Declare(
  polyfit
  GIT_REPOSITORY https://github.com/DiamonDinoia/polyfit.git
  GIT_TAG        a2994771155ed4cd22c2b792b463c42eefca3067
  EXCLUDE_FROM_ALL
)
set(MONOFIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MONOFIT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(polyfit)

add_subdirectory(extern/nda EXCLUDE_FROM_ALL)
set(DMK_JIT_TARGET "")
if (DMK_USE_JIT)
  list(APPEND DMK_CXX_FLAGS "-DDMK_USE_JIT")
  set(RUFUS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(RUFUS_LINK_LLVM_SHARED ON CACHE BOOL "" FORCE)
  # librufus.a is bundled into libdmk.a, so its libLLVM.so dependency becomes ours. RuFuS's own
  # find_package defines the imported target in its directory scope only.
  find_package(LLVM REQUIRED CONFIG)
  set(DMK_JIT_TARGET LLVM)
  add_subdirectory(extern/RuFuS EXCLUDE_FROM_ALL)

  rufus_embed_ir_as_header(jit_kernels src/jit_kernels.cpp
    INCLUDES ${DMK_INCLUDES}
    DEFINITIONS ${DMK_VECLIB_DEFINE}
    FROM_TARGET nda::nda_c
  )
endif()

set(DMK_BOOTSTRAP_SRC src/dmk.cpp src/proxy.cpp src/tree.cpp src/logger.cpp src/util.cpp src/legeexps.cpp
  src/fourier_data.cpp src/tensorprod.cpp src/planewave.cpp src/direct.cpp src/prolate.cpp src/prolate0_eval.cpp
  src/timing.cpp
  ${DMK_TEST_SRC}
  ${DMK_ESP_SRC}
)
# Generated by scripts/generate_aot_kernels, one translation unit per getter
file(GLOB DMK_AOT_KERNEL_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/aot/aot_kernels_*.cpp)
if (NOT DMK_AOT_KERNEL_SRC)
  message(FATAL_ERROR "No generated AOT kernels in src/aot. Restore them with\n"
                      "  git restore src/aot\n"
                      "or, from a build tree that already configures, regenerate from the project root:\n"
                      "  ./build/scripts/generate_aot_kernels")
endif()
set(DMK_AOT_SRC src/aot_evaluator.cpp ${DMK_AOT_KERNEL_SRC})

# Everything needed to compile against the C++ headers, but not to install
add_library(dmk_internal INTERFACE)
target_include_directories(dmk_internal INTERFACE ${DMK_INCLUDES})
target_compile_options(dmk_internal INTERFACE "${DMK_CXX_FLAGS}")
target_link_libraries(dmk_internal INTERFACE ${DMK_OPENMP_TARGET} ${DMK_MPI_TARGET} ${DMK_ESP_TARGET}
  nda::nda_c spdlog::spdlog_header_only doctest::doctest BLAS::BLAS polyfit::polyfit
)
if (DMK_USE_JIT)
  target_link_libraries(dmk_internal INTERFACE RuFuS::rufus jit_kernels)
endif()

add_library(DMKOBJS_BOOTSTRAP OBJECT ${DMK_BOOTSTRAP_SRC})
set_target_properties(DMKOBJS_BOOTSTRAP PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(DMKOBJS_BOOTSTRAP PUBLIC dmk_internal)

add_library(DMKOBJS_AOT OBJECT ${DMK_AOT_SRC})
set_target_properties(DMKOBJS_AOT PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(DMKOBJS_AOT PUBLIC DMKOBJS_BOOTSTRAP)

add_library(dmk_bootstrap STATIC)
target_link_libraries(dmk_bootstrap PUBLIC DMKOBJS_BOOTSTRAP)

set(DMK_OBJECTS $<TARGET_OBJECTS:DMKOBJS_BOOTSTRAP> $<TARGET_OBJECTS:DMKOBJS_AOT>)
if (DMK_GPU_OFFLOAD)
  target_link_libraries(dmk_internal INTERFACE dmk_gpu_backend ${DMK_GPU_JIT_TARGETS})

  # Keep rocThrust and hipCUB's hip::device flags off the host C++ sources.
  set(DMK_DEVICE_SOURCES src/gpu/device_tree.cu src/gpu/pt/metadata.cu)
  set_source_files_properties(${DMK_DEVICE_SOURCES} PROPERTIES LANGUAGE ${DMK_GPU_BACKEND})
  add_library(DMKOBJS_GPU_DEVICE OBJECT ${DMK_DEVICE_SOURCES})
  target_include_directories(DMKOBJS_GPU_DEVICE PRIVATE ${DMK_INCLUDES})
  target_compile_options(DMKOBJS_GPU_DEVICE PRIVATE ${DMK_CXX_FLAGS})
  target_link_libraries(DMKOBJS_GPU_DEVICE PRIVATE dmk_gpu_backend ${DMK_MPI_TARGET})
  if (DMK_GPU_BACKEND STREQUAL "HIP")
    target_link_libraries(DMKOBJS_GPU_DEVICE PRIVATE roc::rocthrust hip::hipcub)
    if (DMK_HAVE_OPENMP)
      target_compile_options(DMKOBJS_GPU_DEVICE PRIVATE -fopenmp)
    endif()
  else()
    target_link_libraries(DMKOBJS_GPU_DEVICE PRIVATE CCCL::CCCL)
    target_compile_options(DMKOBJS_GPU_DEVICE PRIVATE --expt-relaxed-constexpr
      $<$<BOOL:${DMK_HAVE_OPENMP}>:-Xcompiler=-fopenmp>
      $<$<CONFIG:Debug,RelWithDebInfo>:-lineinfo>)
  endif()

  add_library(DMKOBJS_GPU OBJECT
    src/gpu/pt/state.cpp
    src/gpu/pt/tree.cpp
    src/gpu/pt/direct.cpp
    src/gpu/pt/upward.cpp
    src/gpu/pt/tensorprod.cpp
    src/gpu/pt/form_outgoing.cpp
    src/gpu/pt/downward.cpp
    src/gpu/pt/eval_targets.cpp
    src/gpu/pt/self_correction.cpp
    src/gpu/pt/proxy2pw.cpp
    src/gpu/pt/pw2proxy.cpp
    src/gpu/pt/launchers.cpp
    src/gpu/direct/direct_freespace.cpp
    src/gpu/jit/autotune.cpp
    src/gpu/jit/jit_cache.cpp
  )
  target_link_libraries(DMKOBJS_GPU PRIVATE dmk_internal)
  if (DMK_GPU_ESP)
    target_sources(DMKOBJS_GPU_DEVICE PRIVATE src/gpu/esp/sort.cu)
    target_sources(DMKOBJS_GPU PRIVATE
      src/gpu/esp/esp_gpu.cpp src/gpu/esp/short_range.cpp src/gpu/esp/support.cpp)
    target_link_libraries(DMKOBJS_GPU PRIVATE ${DMK_GPU_ESP_TARGET})
  endif()

  list(APPEND DMK_OBJECTS $<TARGET_OBJECTS:DMKOBJS_GPU> $<TARGET_OBJECTS:DMKOBJS_GPU_DEVICE>
    $<TARGET_OBJECTS:dmk_jit_compiler> $<TARGET_OBJECTS:dmk_jit_kernel>)
endif()

# Sources rather than linked object libraries: an exported target may not name a non-exported one.
add_library(dmk STATIC ${DMK_OBJECTS})
add_library(dmk_shared SHARED ${DMK_OBJECTS})
target_link_libraries(dmk_shared PRIVATE dmk_internal ${DMK_GPU_ESP_TARGET})

foreach(dmk_target dmk dmk_shared)
  set_target_properties(${dmk_target} PROPERTIES LINKER_LANGUAGE CXX)
  target_include_directories(${dmk_target} INTERFACE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${DMK_GENERATED_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  if (DMK_HAVE_MPI)
    target_compile_definitions(${dmk_target} INTERFACE DMK_HAVE_MPI)
  endif()
endforeach()

set_target_properties(dmk PROPERTIES EXPORT_NAME dmk_static)
set_target_properties(dmk_shared PROPERTIES OUTPUT_NAME dmk EXPORT_NAME dmk
  VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})

target_link_libraries(dmk INTERFACE ${DMK_MPI_TARGET} ${DMK_OPENMP_TARGET} ${DMK_GPU_TARGET}
  ${DMK_GPU_JIT_TARGETS} ${DMK_JIT_TARGET} ${DMK_GPU_ESP_INTERFACE} BLAS::BLAS)
target_link_libraries(dmk_shared INTERFACE ${DMK_MPI_TARGET})

set(DMK_BUNDLE_TARGETS "")
foreach(dep finufft finufft_common cufinufft ducc0 nda_c rufus)
  if (TARGET ${dep})
    get_target_property(dep_type ${dep} TYPE)
    if (dep_type STREQUAL "STATIC_LIBRARY")
      list(APPEND DMK_BUNDLE_TARGETS ${dep})
    elseif (dep_type STREQUAL "SHARED_LIBRARY")
      message(FATAL_ERROR "${dep} is shared, so it cannot be archived into libdmk.a. "
        "Configure with -DBUILD_SHARED_LIBS=OFF, or delete CMakeCache.txt if it holds a stale ON.")
    endif()
  endif()
endforeach()
if (DMK_BUNDLE_TARGETS)
  set(DMK_BUNDLE_FILES "")
  foreach(dep ${DMK_BUNDLE_TARGETS})
    list(APPEND DMK_BUNDLE_FILES $<TARGET_FILE:${dep}>)
  endforeach()
  string(REPLACE ";" "|" DMK_BUNDLE_FILES_ARG "${DMK_BUNDLE_FILES}")
  add_dependencies(dmk ${DMK_BUNDLE_TARGETS})
  # add_dependencies is order-only; this is what forces the re-archive.
  set_property(TARGET dmk APPEND PROPERTY LINK_DEPENDS ${DMK_BUNDLE_FILES})
  add_custom_command(TARGET dmk POST_BUILD
    COMMAND ${CMAKE_COMMAND}
      -DDMK_AR=${CMAKE_AR}
      -DDMK_APPLE=${APPLE}
      -DDMK_OUTPUT=$<TARGET_FILE:dmk>
      "-DDMK_INPUTS=${DMK_BUNDLE_FILES_ARG}"
      -P ${PROJECT_SOURCE_DIR}/cmake/bundle_static_libs.cmake
    COMMENT "Bundling static dependencies into libdmk.a"
    VERBATIM
  )
endif()

install(TARGETS dmk dmk_shared EXPORT dmkTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
# dmk.h sits at the include root, since every consumer writes #include <dmk.h>
install(FILES include/dmk.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${DMK_GENERATED_INCLUDE_DIR}/dmk/version.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dmk)
install(FILES LICENSE THIRD_PARTY_NOTICES.md
  DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/licenses/dmk)

install(EXPORT dmkTargets NAMESPACE dmk:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dmk)
configure_package_config_file(cmake/dmkConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/dmkConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dmk)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/dmkConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dmkConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/dmkConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dmk)

set(DMK_PC_CFLAGS "")
set(DMK_PC_LIBS_PRIVATE "")
if (DMK_HAVE_MPI)
  list(APPEND DMK_PC_CFLAGS "-DDMK_HAVE_MPI")
  foreach(dir ${MPI_CXX_INCLUDE_DIRS})
    list(APPEND DMK_PC_CFLAGS "-I${dir}")
  endforeach()
  list(APPEND DMK_PC_LIBS_PRIVATE ${MPI_CXX_LIBRARIES})
endif()
if (DMK_HAVE_OPENMP)
  list(APPEND DMK_PC_LIBS_PRIVATE ${OpenMP_CXX_LIBRARIES})
endif()
if (DMK_GPU_OFFLOAD)
  if (DMK_GPU_BACKEND STREQUAL "HIP")
    list(APPEND DMK_PC_LIBS_PRIVATE "-L${HIP_LIB_INSTALL_DIR}")
    if (NOT hiprtc_LIB_INSTALL_DIR STREQUAL HIP_LIB_INSTALL_DIR)
      list(APPEND DMK_PC_LIBS_PRIVATE "-L${hiprtc_LIB_INSTALL_DIR}")
    endif()
    list(APPEND DMK_PC_LIBS_PRIVATE -lamdhip64 -lhiprtc -ldl)
    if (DMK_ROCTX_INCLUDE_DIR AND DMK_ROCTX_LIBRARY)
      list(APPEND DMK_PC_LIBS_PRIVATE ${DMK_ROCTX_LIBRARY})
    endif()
  else()
    list(APPEND DMK_PC_LIBS_PRIVATE "-L${CUDAToolkit_LIBRARY_DIR}" -lcudart -lcuda -lnvrtc -lcufft)
  endif()
endif()
if (DMK_USE_JIT)
  list(APPEND DMK_PC_LIBS_PRIVATE "-L${LLVM_LIBRARY_DIR}" -lLLVM)
endif()
list(APPEND DMK_PC_LIBS_PRIVATE ${BLAS_LIBRARIES})
string(REPLACE ";" " " DMK_PC_CFLAGS "${DMK_PC_CFLAGS}")
string(REPLACE ";" " " DMK_PC_LIBS_PRIVATE "${DMK_PC_LIBS_PRIVATE}")

if (IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
  set(DMK_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
else()
  set(DMK_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
endif()
if (IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
  set(DMK_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
else()
  set(DMK_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
endif()
configure_file(cmake/dmk.pc.in ${CMAKE_CURRENT_BINARY_DIR}/dmk.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dmk.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

if (DMK_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()

if (DMK_BUILD_EXAMPLES)
  add_subdirectory(examples)
  add_subdirectory(scripts)
endif()
