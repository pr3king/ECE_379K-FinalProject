# engine/: the tracker (stage 3).
#
# Provides the header-only target enkf::engine (includes enkf::seq and OpenMP),
# plus run_tracker and test_tracker. Built from the top-level CMakeLists.txt:
#   cmake -S . -B build && cmake --build build
#   ./build/bin/test_tracker
#   ./build/bin/run_tracker data/syn_small --threads 8

add_library(enkf_engine INTERFACE)
add_library(enkf::engine ALIAS enkf_engine)
target_include_directories(enkf_engine INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(enkf_engine INTERFACE enkf::seq)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(enkf_engine INTERFACE OpenMP::OpenMP_CXX)
else()
  message(WARNING "OpenMP not found: the CPU tracker will build but run on one thread")
endif()

# -march=native lets the compiler use AVX2/AVX-512 for the per-member loops.
# Turn it off when building binaries to run on a different machine.
option(ENKF_NATIVE "Optimize for the build machine's CPU" ON)
if(ENKF_NATIVE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(enkf_engine INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
endif()

add_executable(run_tracker apps/run_tracker.cpp)
target_link_libraries(run_tracker PRIVATE enkf::engine)
option(ENKF_REPORT_TRACE "Mark timed tracker frames with NVTX for the report trace" OFF)
if(ENKF_REPORT_TRACE)
  if(NOT ENKF_ENABLE_CUDA)
    message(FATAL_ERROR "ENKF_REPORT_TRACE requires the CUDA toolkit")
  endif()
  target_compile_definitions(run_tracker PRIVATE ENKF_REPORT_TRACE=1)
  target_include_directories(run_tracker PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(run_tracker PRIVATE ${CMAKE_DL_LIBS})
endif()

if(ENKF_ENABLE_CUDA)
  add_library(enkf_cuda STATIC src/cuda_filter.cu src/hybrid_tracker.cpp)
  target_link_libraries(enkf_cuda PUBLIC enkf::engine)
  target_compile_definitions(enkf_cuda INTERFACE ENKF_ENABLE_CUDA=1)
  set_target_properties(enkf_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(enkf_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  endif()
  target_link_libraries(run_tracker PRIVATE enkf_cuda)
  add_executable(test_hybrid_tracker tests/test_hybrid_tracker.cpp)
  target_link_libraries(test_hybrid_tracker PRIVATE enkf_cuda)
endif()

add_executable(test_tracker tests/test_tracker.cpp)
target_link_libraries(test_tracker PRIVATE enkf::engine)
