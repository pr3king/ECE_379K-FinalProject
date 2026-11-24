# Top-level build for the whole project.
#
#   cmake -S . -B build && cmake --build build
#
# Each stage adds its own subdirectory. enkf_data provides the enkf::seq
# target (loader + fake detector headers); later stages link against it:
#   target_link_libraries(my_target PRIVATE enkf::seq)

cmake_minimum_required(VERSION 3.18)
project(enkf_tracking LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(ENKF_ENABLE_CUDA "Build the CUDA EnKF and enable the hybrid tracker" OFF)
if(ENKF_ENABLE_CUDA)
  enable_language(CUDA)
endif()

# Stages 1-2: loader, fake detector, and their tools/tests
set(ENKF_DATA_BUILD_TOOLS ON CACHE BOOL "Build enkf_data tools and tests")
add_subdirectory(enkf_data/cpp enkf_data)

# Stage 3+: added as each one gets a CMakeLists.txt
foreach(stage engine gui bench)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${stage}/CMakeLists.txt)
    add_subdirectory(${stage})
  endif()
endforeach()
