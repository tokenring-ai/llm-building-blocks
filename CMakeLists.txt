# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(llm_building_blocks LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Each back end is built when its compiler is present. For CUDA, set CMAKE_CUDA_ARCHITECTURES to
# build for a card other than the one in this machine.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

# lbb_implementation(SOURCES...): called from primitives/<primitive>/impl/<name>/CMakeLists.txt.
# Builds build/lib/<primitive>/<name>.so, where the harness looks for it.
function(lbb_implementation)
  get_filename_component(name ${CMAKE_CURRENT_SOURCE_DIR} NAME)
  get_filename_component(primitive ${CMAKE_CURRENT_SOURCE_DIR}/../.. ABSOLUTE)
  get_filename_component(primitive ${primitive} NAME)
  set(target ${primitive}-${name})
  add_library(${target} MODULE ${ARGN})
  target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR}/harness)
  set_target_properties(${target} PROPERTIES PREFIX "" OUTPUT_NAME ${name} CXX_VISIBILITY_PRESET default
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib/${primitive})
  set(LBB_TARGET ${target} PARENT_SCOPE)
endfunction()

file(GLOB implementations CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/primitives/*/impl/*/CMakeLists.txt)
foreach(file ${implementations})
  get_filename_component(dir ${file} DIRECTORY)
  add_subdirectory(${dir})
endforeach()
