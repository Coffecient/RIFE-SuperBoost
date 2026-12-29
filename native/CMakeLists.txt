cmake_minimum_required(VERSION 3.25)
project(rife_superboost VERSION 0.1.0 LANGUAGES CXX CUDA)
# The TensorRT backend is only supported on Windows x64 with MSVC currently.
if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "The TensorRT backend requires Windows x64 and MSVC")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
find_package(CUDAToolkit 13.2 REQUIRED)
set(CUDA_SERIES "${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")
if(NOT CUDA_SERIES STREQUAL "13.2" OR NOT CMAKE_CUDA_COMPILER_VERSION MATCHES "^13[.]2([.]|$)")
  message(FATAL_ERROR "The cu13 wheel requires CUDA 13.2; found Toolkit ${CUDAToolkit_VERSION} and compiler ${CMAKE_CUDA_COMPILER_VERSION}")
endif()

# Keep versioned dependency sources and SDKs separate from per-build CMake state.
get_filename_component(RSB_DEP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.dep" ABSOLUTE)
set(TENSORRT_ROOT "${RSB_DEP_DIR}/tensorrt/cu13/TensorRT-10.16.1.11" CACHE PATH "Official TensorRT 10.16.1.11 SDK")
file(READ "${TENSORRT_ROOT}/include/NvInferVersion.h" TRT_VERSION_HEADER)
foreach(PART MAJOR MINOR PATCH BUILD)
  string(REGEX MATCH "#define TRT_${PART}_ENTERPRISE +([0-9]+)" MATCH "${TRT_VERSION_HEADER}")
  set(TRT_${PART} "${CMAKE_MATCH_1}")
endforeach()
set(TRT_VERSION "${TRT_MAJOR}.${TRT_MINOR}.${TRT_PATCH}.${TRT_BUILD}")
if(NOT TRT_VERSION STREQUAL "10.16.1.11")
  message(FATAL_ERROR "An exact TensorRT 10.16.1.11 SDK is required")
endif()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/sdk-info.json" CONTENT [=[
{"tensorrt":"@TRT_VERSION@", "cuda":"@CUDA_SERIES@", "cuda_toolkit":"@CUDAToolkit_VERSION@", "cuda_compiler":"@CMAKE_CUDA_COMPILER_VERSION@"}
]=] @ONLY)
foreach(LIB nvinfer nvonnxparser)
  add_library(TRT_${LIB} SHARED IMPORTED)
  set_target_properties(TRT_${LIB} PROPERTIES
    IMPORTED_IMPLIB "${TENSORRT_ROOT}/lib/${LIB}_10.lib"
    IMPORTED_LOCATION "${TENSORRT_ROOT}/bin/${LIB}_10.dll"
    INTERFACE_INCLUDE_DIRECTORIES "${TENSORRT_ROOT}/include")
endforeach()

include(FetchContent)
set(RSB_CLI11_VERSION "2.7.2")
FetchContent_Declare(CLI11
  SOURCE_DIR "${RSB_DEP_DIR}/cli11/CLI11-${RSB_CLI11_VERSION}"
  DOWNLOAD_DIR "${RSB_DEP_DIR}/cli11"
  URL "https://github.com/CLIUtils/CLI11/releases/download/v${RSB_CLI11_VERSION}/CLI11-${RSB_CLI11_VERSION}-Source.zip"
  URL_HASH SHA256=ef72f9db39475b23f85a1e4ed3dcf895c6dd62d48130516033d33b882cb5dd05)
FetchContent_MakeAvailable(CLI11)

add_library(rsb_fusions OBJECT fusion_plugin.cpp fusion.cu)
target_link_libraries(rsb_fusions PRIVATE TRT_nvinfer CUDA::cudart_static)
add_library(rsb_runtime SHARED runtime.cpp transfer.cu $<TARGET_OBJECTS:rsb_fusions>)
target_link_libraries(rsb_runtime PRIVATE TRT_nvinfer CUDA::cudart_static)
add_executable(rsb_builder builder_cli.cpp builder.cpp $<TARGET_OBJECTS:rsb_fusions>)
target_link_libraries(rsb_builder PRIVATE CLI11::CLI11 TRT_nvinfer TRT_nvonnxparser CUDA::cudart_static)
add_executable(rsb_progress progress.cpp)
foreach(TARGET rsb_runtime rsb_builder rsb_progress rsb_fusions)
  target_compile_definitions(${TARGET} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(${TARGET} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3,/utf-8,/MT>)
  set_target_properties(${TARGET} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endforeach()
