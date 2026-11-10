# Header-only libraries for the EnKF project's data stages, plus tools and tests.
#
#   enkf/seq_loader.hpp     load a sequence directory          (stage 1)
#   enkf/detector.hpp       fake detector, CPU                 (stage 2)
#   enkf/detector_gpu.cuh   fake detector, GPU (needs CUDA)    (stage 2)
#
# Standalone:
#   cmake -S cpp -B build && cmake --build build
#   ./build/test_detector && ./build/seq_info data/syn_small
#
# From your engine's CMakeLists.txt:
#   add_subdirectory(path/to/enkf_data/cpp enkf_data)
#   target_link_libraries(your_engine PRIVATE enkf::seq)
#   // then: #include <enkf/seq_loader.hpp>, <enkf/detector.hpp>, <enkf/detector_gpu.cuh>

cmake_minimum_required(VERSION 3.18)
project(enkf_data LANGUAGES CXX)

add_library(enkf_seq INTERFACE)
add_library(enkf::seq ALIAS enkf_seq)
target_include_directories(enkf_seq INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(enkf_seq INTERFACE cxx_std_17)

# Tools and tests build when this directory is built on its own, or when the
# parent project sets ENKF_DATA_BUILD_TOOLS=ON (the top-level CMakeLists does).
if(ENKF_DATA_BUILD_TOOLS OR PROJECT_IS_TOP_LEVEL OR NOT DEFINED PROJECT_IS_TOP_LEVEL)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()

  add_executable(seq_info tools/seq_info.cpp)
  add_executable(detector_demo tools/detector_demo.cpp)
  add_executable(test_detector tests/test_detector.cpp)
  foreach(t seq_info detector_demo test_detector)
    target_link_libraries(${t} PRIVATE enkf::seq)
  endforeach()

  # GPU test, only if a CUDA compiler is available (e.g. on a Lonestar6 GPU node).
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 80)  # A100
    endif()
    add_executable(test_detector_gpu tests/test_detector_gpu.cu)
    target_link_libraries(test_detector_gpu PRIVATE enkf::seq)
    set_target_properties(test_detector_gpu PROPERTIES CUDA_STANDARD 17)
  else()
    message(STATUS "No CUDA compiler found: skipping test_detector_gpu")
  endif()
endif()
