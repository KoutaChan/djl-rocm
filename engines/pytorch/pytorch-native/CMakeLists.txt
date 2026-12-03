cmake_minimum_required(VERSION 3.6 FATAL_ERROR)

project(djl_torch)

# Unix Makefiles and Ninja are single-configuration generators, so passing
# --config Release to `cmake --build` does not select optimized compiler flags.
# Default those generators to Release while still allowing callers to request
# Debug or RelWithDebInfo explicitly.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Native build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

option(BUILD_ANDROID "Build the static djl_torch jni linked with libtorch statically" OFF)
option(REQUIRE_DISTRIBUTED_NCCL "Fail if native distributed NCCL/RCCL support cannot be built" OFF)

if(BUILD_ANDROID AND NOT DEFINED ANDROID_ABI)
    message(FATAL_ERROR "Please specify ANDROID_ABI!")
endif()

# Without a GPU on the build machine, libtorch falls back to a short list of
# CUDA architectures without PTX (for CUDA 12: 5.0 and 8.0 or newer), so the
# DJL kernels would not load on Pascal, Volta or Turing GPUs. Unless the caller
# chooses the architectures, build every discrete-GPU architecture that nvcc
# can target, and PTX for the newest one so that later GPUs can still run them.
if(USE_CUDA AND NOT USE_ROCM AND NOT BUILD_ANDROID
        AND NOT DEFINED TORCH_CUDA_ARCH_LIST AND "$ENV{TORCH_CUDA_ARCH_LIST}" STREQUAL "")
    if(NOT "$ENV{CUDACXX}" STREQUAL "")
        set(DJL_NVCC "$ENV{CUDACXX}")
    else()
        find_program(DJL_NVCC nvcc HINTS ENV CUDA_HOME ENV CUDA_PATH PATH_SUFFIXES bin)
    endif()
    if(NOT DJL_NVCC)
        message(FATAL_ERROR "nvcc was not found. Set CUDACXX, CUDA_HOME or TORCH_CUDA_ARCH_LIST.")
    endif()
    execute_process(COMMAND "${DJL_NVCC}" --list-gpu-code
                    OUTPUT_VARIABLE DJL_NVCC_GPU_CODES
                    RESULT_VARIABLE DJL_NVCC_RESULT
                    ERROR_QUIET)
    string(REGEX MATCHALL "sm_[0-9]+" DJL_NVCC_SM_CODES "${DJL_NVCC_GPU_CODES}")
    if(NOT DJL_NVCC_RESULT EQUAL 0 OR NOT DJL_NVCC_SM_CODES)
        message(FATAL_ERROR "${DJL_NVCC} --list-gpu-code failed. Set TORCH_CUDA_ARCH_LIST to choose the CUDA architectures.")
    endif()
    # Jetson, DRIVE and DGX Spark GPUs are integrated into Arm hosts.
    if(NOT CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        list(REMOVE_ITEM DJL_NVCC_SM_CODES sm_53 sm_62 sm_72 sm_87 sm_101 sm_110 sm_121)
    endif()
    set(TORCH_CUDA_ARCH_LIST "")
    foreach(DJL_SM_CODE IN LISTS DJL_NVCC_SM_CODES)
        string(SUBSTRING "${DJL_SM_CODE}" 3 -1 DJL_SM_NUMBER)
        math(EXPR DJL_SM_MAJOR "${DJL_SM_NUMBER} / 10")
        math(EXPR DJL_SM_MINOR "${DJL_SM_NUMBER} % 10")
        list(APPEND TORCH_CUDA_ARCH_LIST "${DJL_SM_MAJOR}.${DJL_SM_MINOR}")
    endforeach()
    list(LENGTH TORCH_CUDA_ARCH_LIST DJL_SM_COUNT)
    math(EXPR DJL_SM_LAST "${DJL_SM_COUNT} - 1")
    list(GET TORCH_CUDA_ARCH_LIST ${DJL_SM_LAST} DJL_SM_NEWEST)
    list(REMOVE_AT TORCH_CUDA_ARCH_LIST ${DJL_SM_LAST})
    list(APPEND TORCH_CUDA_ARCH_LIST "${DJL_SM_NEWEST}+PTX")
    message(STATUS "Building DJL CUDA kernels for GPU arch: ${TORCH_CUDA_ARCH_LIST}")
endif()

if(NOT BUILD_ANDROID)
    message("Building djl_torch with the host...")
    find_package(Torch REQUIRED)

    set(JAVA_AWT_LIBRARY NotNeeded)
    set(JAVA_AWT_INCLUDE_PATH NotNeeded)
    find_package(JNI REQUIRED)

    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
else()
    message("Building djl_torch with ${ANDROID_ABI}...")
    # The dependency of the cpuinfo clong.c
    find_library(log-lib log)
    # It is required to set those when using library elsewhere than Android SDK dir during the cross-compiling
    set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY BOTH)
    set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE BOTH)
    set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)
endif()

# find utils header
find_path(UTILS_INCLUDE_DIR NAMES djl/utils.h PATHS ${PROJECT_SOURCE_DIR}/../../../api/src/main/native REQUIRED)

set(SOURCE_FILES
    "src/main/native/djl_pytorch_utils.h"
    "src/main/native/djl_pytorch_kernel_backend.h"
    "src/main/native/djl_pytorch_layer_norm_kernels.h"
    "src/main/native/djl_pytorch_accelerator.h"
    "src/main/native/djl_pytorch_accelerator.cc"
    "src/main/native/djl_pytorch_fusion.h"
    "src/main/native/djl_pytorch_fusion.cc"
    "src/main/native/djl_pytorch_fusion_backend.h"
    "src/main/native/djl_pytorch_fusion_kernels.h"
    "src/main/native/djl_pytorch_launch_config.h"
    "src/main/native/djl_pytorch_launch_config.cc"
    "src/main/native/djl_pytorch_structured_attention.h"
    "src/main/native/djl_pytorch_structured_attention.cc"
    "src/main/native/djl_pytorch_packed_relation_attention.h"
    "src/main/native/djl_pytorch_packed_relation_attention_kernels.h"
    "src/main/native/djl_pytorch_packed_relation_attention.cc"
    "src/main/native/djl_pytorch_attention.h"
    "src/main/native/djl_pytorch_attention.cc"
    "src/main/native/djl_pytorch_rocm_attention.h"
    "src/main/native/djl_pytorch_rocm_attention.cc"
    "src/main/native/djl_pytorch_single_query_attention.h"
    "src/main/native/djl_pytorch_short_attention.h"
    "src/main/native/djl_pytorch_masked_categorical.h"
    "src/main/native/djl_pytorch_masked_categorical.cc"
    "src/main/native/djl_pytorch_routing_masks.h"
    "src/main/native/djl_pytorch_routing_masks.cc"
    "src/main/native/djl_pytorch_row_ops.h"
    "src/main/native/djl_pytorch_row_ops.cc"
    "src/main/native/djl_pytorch_layer_norm.h"
    "src/main/native/djl_pytorch_layer_norm.cc"
    "src/main/native/djl_pytorch_projected_residual_mlp.h"
    "src/main/native/djl_pytorch_projected_residual_mlp.cc"
    "src/main/native/djl_pytorch_flat_gradient.h"
    "src/main/native/djl_pytorch_flat_gradient.cc"
    "src/main/native/djl_pytorch_tensor_copy.h"
    "src/main/native/djl_pytorch_tensor_copy.cc"
    "src/main/native/djl_pytorch_java_buffer.h"
    "src/main/native/djl_pytorch_java_buffer.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_tensor_copy.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_system.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_fusion.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_autocast.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_nn_functional.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_inference.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_ivalue.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_optim.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_flat_gradient.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_distributed.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_torch_comparison.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_tensor.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_torch_creation.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_torch_isjm.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_torch_pointwise.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_torch_reduction.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_torch_random_sampling.cc"
    "src/main/native/ai_djl_pytorch_jni_PyTorchLibrary_torch_other.cc"
    "src/main/native/djl_pytorch_jni_log.cc"
    "src/main/native/djl_pytorch_jni_log.h"
    "src/main/native/djl_pytorch_jni_exception.h"
    "src/main/native/ai_djl_pytorch_jni_cache.h"
    "src/main/native/ai_djl_pytorch_jni_cache.cc")

# ROCm libtorch also enables USE_CUDA. Select exactly one kernel compiler,
# with ROCm taking precedence; CPU and Android retain the portable sources.
if(USE_ROCM AND NOT BUILD_ANDROID)
    if(DEFINED ENV{PYTORCH_ROCM_ARCH} AND NOT "$ENV{PYTORCH_ROCM_ARCH}" STREQUAL "")
        set(CMAKE_HIP_ARCHITECTURES "$ENV{PYTORCH_ROCM_ARCH}")
        message(STATUS "Building DJL ROCm kernels for GPU arch: ${CMAKE_HIP_ARCHITECTURES}")
    endif()
    enable_language(HIP)
    # Some ROCm libtorch CMake packages leave the configuration-specific HIP
    # flags empty. Preserve explicit caller overrides, but restore the standard
    # optimized defaults when the selected configuration would otherwise
    # compile device kernels without optimization.
    if(NOT DEFINED CMAKE_HIP_FLAGS_RELEASE OR CMAKE_HIP_FLAGS_RELEASE STREQUAL "")
        set(CMAKE_HIP_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "HIP Release flags" FORCE)
    endif()
    if(NOT DEFINED CMAKE_HIP_FLAGS_RELWITHDEBINFO OR CMAKE_HIP_FLAGS_RELWITHDEBINFO STREQUAL "")
        set(CMAKE_HIP_FLAGS_RELWITHDEBINFO "-O2 -g -DNDEBUG" CACHE STRING "HIP RelWithDebInfo flags" FORCE)
    endif()
    if(NOT DEFINED CMAKE_HIP_FLAGS_MINSIZEREL OR CMAKE_HIP_FLAGS_MINSIZEREL STREQUAL "")
        set(CMAKE_HIP_FLAGS_MINSIZEREL "-Os -DNDEBUG" CACHE STRING "HIP MinSizeRel flags" FORCE)
    endif()
    set(ROCM_KERNEL_SOURCES
        "src/main/native/djl_pytorch_fusion_kernels.hip"
        "src/main/native/djl_pytorch_rocm_kernels.hip"
        "src/main/native/djl_pytorch_single_query_attention.hip"
        "src/main/native/djl_pytorch_short_attention.hip"
        "src/main/native/djl_pytorch_packed_relation_attention.hip")
    list(APPEND SOURCE_FILES ${ROCM_KERNEL_SOURCES}
        "src/main/native/djl_pytorch_rocm_launch_config.cc")
    set_source_files_properties(${ROCM_KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)
elseif(USE_CUDA AND NOT BUILD_ANDROID)
    enable_language(CUDA)
    set(CUDA_KERNEL_SOURCES
        "src/main/native/djl_pytorch_fusion_kernels.cu"
        "src/main/native/djl_pytorch_layer_norm_cuda.cu"
        "src/main/native/djl_pytorch_masked_categorical_cuda.cu"
        "src/main/native/djl_pytorch_nn_functional_cuda.cu"
        "src/main/native/djl_pytorch_packed_relation_attention_cuda.cu"
        "src/main/native/djl_pytorch_routing_masks_cuda.cu"
        "src/main/native/djl_pytorch_row_ops_cuda.cu"
        "src/main/native/djl_pytorch_structured_attention_cuda.cu")
    list(APPEND SOURCE_FILES ${CUDA_KERNEL_SOURCES})
    set_source_files_properties(${CUDA_KERNEL_SOURCES} PROPERTIES LANGUAGE CUDA)
endif()

if(PT_VERSION)
    add_compile_definitions(${PT_VERSION})
endif()

set(DISTRIBUTED_NCCL_INCLUDE_DIR "")
set(DISTRIBUTED_RCCL_TARGET "")
if(USE_CUDA AND NOT BUILD_ANDROID)
    if(USE_ROCM)
        find_package(rccl CONFIG QUIET)
        if(rccl_FOUND)
            if(TARGET roc::rccl)
                set(DISTRIBUTED_RCCL_TARGET roc::rccl)
            elseif(TARGET rccl)
                set(DISTRIBUTED_RCCL_TARGET rccl)
            elseif(TARGET rccl::rccl)
                set(DISTRIBUTED_RCCL_TARGET rccl::rccl)
            endif()
        endif()
        if(DISTRIBUTED_RCCL_TARGET)
            add_compile_definitions(USE_DISTRIBUTED_NCCL)
            message(STATUS "Native distributed RCCL support enabled via ${DISTRIBUTED_RCCL_TARGET}")
        else()
            if(REQUIRE_DISTRIBUTED_NCCL)
                message(FATAL_ERROR "Native distributed RCCL support was requested, but a supported rccl CMake target was not found.")
            else()
                message(WARNING "Supported rccl CMake target not found; native distributed training will use JNI fallback stubs")
            endif()
        endif()
    else()
        find_path(DISTRIBUTED_NCCL_INCLUDE_DIR NAMES nccl.h HINTS $ENV{NCCL_INCLUDE_DIR})
        if(NOT DISTRIBUTED_NCCL_INCLUDE_DIR)
            find_path(DISTRIBUTED_NCCL_INCLUDE_DIR
                NAMES nccl.h
                HINTS
                    $ENV{NCCL_ROOT}
                    $ENV{CUDA_HOME}
                    $ENV{CUDA_PATH}
                    /usr/local/cuda
                PATH_SUFFIXES include)
        endif()
        if(DISTRIBUTED_NCCL_INCLUDE_DIR)
            add_compile_definitions(USE_DISTRIBUTED_NCCL)
            message(STATUS "Native distributed NCCL support enabled: ${DISTRIBUTED_NCCL_INCLUDE_DIR}")
        else()
            if(REQUIRE_DISTRIBUTED_NCCL)
                message(FATAL_ERROR "Native distributed NCCL support was requested, but nccl.h was not found.")
            else()
                message(WARNING "nccl.h not found; native distributed training will use JNI fallback stubs")
            endif()
        endif()
    endif()
endif()

add_library(djl_torch SHARED ${SOURCE_FILES})
set_property(TARGET djl_torch PROPERTY CXX_STANDARD 17)
if((USE_CUDA OR USE_ROCM) AND NOT BUILD_ANDROID)
    target_compile_definitions(djl_torch PRIVATE DJL_USE_ACCELERATOR_GRAPH)
endif()
if(USE_ROCM AND NOT BUILD_ANDROID)
    target_compile_definitions(djl_torch PRIVATE DJL_USE_FUSION_KERNELS DJL_USE_ROCM_KERNELS)
    set_property(TARGET djl_torch PROPERTY HIP_STANDARD 17)
    find_path(HIPBLASLT_INCLUDE_DIR
        NAMES hipblaslt/hipblaslt.h
        HINTS $ENV{ROCM_PATH} /opt/rocm
        PATH_SUFFIXES include
        REQUIRED)
    find_library(HIPBLASLT_LIBRARY
        NAMES hipblaslt
        HINTS $ENV{ROCM_PATH} /opt/rocm
        PATH_SUFFIXES lib lib64
        REQUIRED)
    target_include_directories(djl_torch PRIVATE ${HIPBLASLT_INCLUDE_DIR})
    target_link_libraries(djl_torch ${HIPBLASLT_LIBRARY})

    file(STRINGS "${HIPBLASLT_INCLUDE_DIR}/hipblaslt/hipblaslt.h"
        HIPBLASLT_SWISH_BIAS_DECLARATION
        REGEX "HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT")
    if(HIPBLASLT_SWISH_BIAS_DECLARATION)
        target_compile_definitions(djl_torch PRIVATE DJL_USE_HIPBLASLT_SWISH_BIAS)
        message(STATUS "hipBLASLt Swish-bias GEMM enabled")
    else()
        message(STATUS "hipBLASLt Swish-bias GEMM unavailable; using separate GEMM and SiLU kernels")
    endif()

    # AOTriton is packaged with ROCm-enabled libtorch. Its device-property caches in
    # releases up to 0.11.2 are initialized lazily without internal synchronization.
    # Link its public utility API when available so DJL can initialize those caches
    # before concurrent SDPA dispatch begins.
    find_path(AOTRITON_INCLUDE_DIR
        NAMES aotriton/util.h
        PATHS "${TORCH_INSTALL_PREFIX}/include"
        NO_DEFAULT_PATH)
    find_library(AOTRITON_LIBRARY
        NAMES aotriton_v2
        PATHS "${TORCH_INSTALL_PREFIX}/lib" "${TORCH_INSTALL_PREFIX}/lib64"
        NO_DEFAULT_PATH)
    if(AOTRITON_INCLUDE_DIR AND AOTRITON_LIBRARY)
        target_compile_definitions(djl_torch PRIVATE DJL_USE_AOTRITON)
        target_include_directories(djl_torch PRIVATE ${AOTRITON_INCLUDE_DIR})
        target_link_libraries(djl_torch ${AOTRITON_LIBRARY})
        message(STATUS "AOTriton SDPA cache initialization enabled: ${AOTRITON_LIBRARY}")
    else()
        message(STATUS "AOTriton public utility API not found; SDPA cache initialization disabled")
    endif()
elseif(USE_CUDA AND NOT BUILD_ANDROID)
    target_compile_definitions(djl_torch PRIVATE DJL_USE_FUSION_KERNELS DJL_USE_CUDA_FUSION_KERNELS DJL_USE_CUDA_KERNELS)
    set_property(TARGET djl_torch PROPERTY CUDA_STANDARD 17)
endif()

# build host
if(NOT BUILD_ANDROID)
    target_link_libraries(djl_torch "${TORCH_LIBRARIES}")
    if(DISTRIBUTED_RCCL_TARGET)
        target_link_libraries(djl_torch ${DISTRIBUTED_RCCL_TARGET})
    endif()
    target_include_directories(djl_torch PUBLIC build/include ${JNI_INCLUDE_DIRS} ${UTILS_INCLUDE_DIR})
    if(DISTRIBUTED_NCCL_INCLUDE_DIR)
        target_include_directories(djl_torch PUBLIC ${DISTRIBUTED_NCCL_INCLUDE_DIR})
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # Search beside the JNI library first for the packaged libtorch files.
        set_target_properties(djl_torch PROPERTIES
                BUILD_WITH_INSTALL_RPATH TRUE
                INSTALL_RPATH "$ORIGIN")
    endif()
    # The following code block is suggested to be used on Windows.
    # According to https://github.com/pytorch/pytorch/issues/25457,
    # the DLLs need to be copied to avoid memory errors.
    if(MSVC)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /MP")
        file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
        # An override directory may already contain an older JNI build. Never copy it back over
        # the target that was just linked.
        list(FILTER TORCH_DLLS EXCLUDE REGEX "djl_torch\\.dll$")
        add_custom_command(TARGET djl_torch
                POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${TORCH_DLLS}
                $<TARGET_FILE_DIR:djl_torch>)
    endif(MSVC)
else()
    # build android
    # function to static link the libtorch to djl_pytorch
    function(import_static_lib name)
        add_library(${name} STATIC IMPORTED)
        set_property(
            TARGET ${name}
            PROPERTY IMPORTED_LOCATION
            ${CMAKE_CURRENT_SOURCE_DIR}/libtorch_android/${ANDROID_ABI}/lib/${name}.a)
    endfunction(import_static_lib)
    list(APPEND LIBS libtorch libtorch_cpu libc10 libnnpack libXNNPACK libpytorch_qnnpack libpthreadpool libeigen_blas libcpuinfo libclog libVulkanWrapper)
    foreach(lib IN LISTS LIBS)
        import_static_lib(${lib})
    endforeach()

    target_include_directories(djl_torch PUBLIC build/include libtorch_android/${ANDROID_ABI}/include libtorch_android/${ANDROID_ABI}/include/torch/csrc/api/include ${UTILS_INCLUDE_DIR})
    target_link_libraries(djl_torch
        -Wl,--gc-sections
        -Wl,--whole-archive
        libtorch
        libtorch_cpu
        -Wl,--no-whole-archive
        libc10
        libnnpack
        libXNNPACK
        libpytorch_qnnpack
        libpthreadpool
        libeigen_blas
        libcpuinfo
        libclog
        libVulkanWrapper
        ${log-lib}
    )
endif()
