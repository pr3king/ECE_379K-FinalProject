# gui/: the live demo.
#
#   test_demo   headless tests of the demo logic (always built)
#   enkf_gui    the window (Dear ImGui + GLFW + OpenGL), built when ENKF_BUILD_GUI is ON
#
# The first configure downloads Dear ImGui and GLFW (needs internet once;
# afterwards they're cached in the build folder). Defaults: ON on Windows and
# macOS, OFF on Linux (where GLFW needs X11 development packages, and the
# cluster has no display anyway). Override with -DENKF_BUILD_GUI=ON/OFF.

add_executable(test_demo tests/test_demo.cpp)
target_include_directories(test_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_demo PRIVATE enkf::engine)
if(TARGET enkf_cuda)
  target_link_libraries(test_demo PRIVATE enkf_cuda)
endif()

if(WIN32 OR APPLE)
  set(_enkf_gui_default ON)
else()
  set(_enkf_gui_default OFF)
endif()
option(ENKF_BUILD_GUI "Build the live demo GUI (downloads Dear ImGui and GLFW)" ${_enkf_gui_default})
if(NOT ENKF_BUILD_GUI)
  message(STATUS "enkf_gui: skipped (configure with -DENKF_BUILD_GUI=ON to build it)")
  return()
endif()

include(FetchContent)
find_package(OpenGL REQUIRED)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)  # X11 only on Linux: fewer system packages needed
FetchContent_Declare(glfw
  GIT_REPOSITORY https://github.com/glfw/glfw.git
  GIT_TAG 3.4
  GIT_SHALLOW TRUE)

FetchContent_Declare(imgui
  GIT_REPOSITORY https://github.com/ocornut/imgui.git
  GIT_TAG v1.91.9
  GIT_SHALLOW TRUE)

# Dear ImGui has no CMakeLists.txt, so MakeAvailable just downloads it and we
# compile its sources ourselves below.
FetchContent_MakeAvailable(glfw imgui)

add_library(imgui STATIC
  ${imgui_SOURCE_DIR}/imgui.cpp
  ${imgui_SOURCE_DIR}/imgui_demo.cpp   # not used, but some debug tools in imgui.cpp link against it
  ${imgui_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui PUBLIC glfw OpenGL::GL)

add_executable(enkf_gui src/main.cpp)
target_include_directories(enkf_gui PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(enkf_gui PRIVATE imgui enkf::engine)
if(TARGET enkf_cuda)
  target_link_libraries(enkf_gui PRIVATE enkf_cuda)
endif()
if(APPLE)
  target_compile_definitions(enkf_gui PRIVATE GL_SILENCE_DEPRECATION)
endif()
