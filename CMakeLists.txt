cmake_minimum_required(VERSION 3.18)
project(tinyformer_sahi CXX)

# Default to Release: a Debug build makes inference many times slower.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)
find_package(OpenMP REQUIRED COMPONENTS CXX)

# ONNX Runtime + its WebGPU plugin: third_party/onnxruntime (fetched by
# tools/get_onnxruntime.sh on first configure), or your own package with
# -DONNXRUNTIME_ROOT=<dir with include/ and lib/>.
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH
    "ONNX Runtime directory (include/ and lib/, with libonnxruntime_providers_webgpu.so)")
if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h"
   AND ONNXRUNTIME_ROOT STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")
    message(STATUS "Fetching ONNX Runtime and the WebGPU plugin (tools/get_onnxruntime.sh) ...")
    execute_process(COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tools/get_onnxruntime.sh"
                    RESULT_VARIABLE _ort_rc)
    if(NOT _ort_rc EQUAL 0)
        message(FATAL_ERROR "tools/get_onnxruntime.sh failed; run it by hand to see why "
                            "(needs python3 with pip, git and unzip)")
    endif()
endif()
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
          HINTS "${ONNXRUNTIME_ROOT}/include" "${ONNXRUNTIME_ROOT}/include/onnxruntime"
          NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIBRARY onnxruntime HINTS "${ONNXRUNTIME_ROOT}/lib" "${ONNXRUNTIME_ROOT}/lib64"
             NO_DEFAULT_PATH)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime not found in ${ONNXRUNTIME_ROOT}: run tools/get_onnxruntime.sh, "
                        "or pass -DONNXRUNTIME_ROOT=<dir with include/ and lib/>")
endif()
get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
set(_webgpu_plugin "${ONNXRUNTIME_LIB_DIR}/libonnxruntime_providers_webgpu.so")
if(NOT EXISTS "${_webgpu_plugin}")
    message(WARNING "No libonnxruntime_providers_webgpu.so in ${ONNXRUNTIME_LIB_DIR}: only the CPU backend "
                    "will work (or pass --webgpu-plugin at run time)")
endif()

add_executable(tinyformer_sahi main.cpp region_detector.cpp ort_runner.cpp onnx_meta.cpp)
target_include_directories(tinyformer_sahi PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(tinyformer_sahi PRIVATE ${OpenCV_LIBS} OpenMP::OpenMP_CXX "${ONNXRUNTIME_LIBRARY}" ${CMAKE_DL_LIBS})
target_compile_definitions(tinyformer_sahi PRIVATE TINYFORMER_WEBGPU_PLUGIN="${_webgpu_plugin}")
target_compile_options(tinyformer_sahi PRIVATE -Wall -Wextra -O3)
# Find libonnxruntime.so (and the plugin next to it) at run time without LD_LIBRARY_PATH
set_target_properties(tinyformer_sahi PROPERTIES BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}")

file(READ "${ONNXRUNTIME_ROOT}/VERSION" _ort_version LIMIT 64)
string(STRIP "${_ort_version}" _ort_version)
message(STATUS "tinyformer_sahi: ONNX Runtime ${_ort_version} (${ONNXRUNTIME_LIB_DIR}) | backends: webgpu, cpu | "
               "${CMAKE_BUILD_TYPE}")
