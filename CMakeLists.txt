# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(llm_building_blocks LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Each back end is built when its tools are present; an implementation's CMakeLists.txt asks for its
# own with if(LBB_CUDA), if(LBB_ROCM), if(LBB_VULKAN) or if(LBB_METAL). To build for another GPU than
# this machine's, set CMAKE_CUDA_ARCHITECTURES or CMAKE_HIP_ARCHITECTURES.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(LBB_CUDA ON)
endif()

list(APPEND CMAKE_PREFIX_PATH /opt/rocm)
if(NOT APPLE AND NOT CMAKE_HIP_COMPILER AND EXISTS /opt/rocm/lib/llvm/bin/clang++)
  set(CMAKE_HIP_COMPILER /opt/rocm/lib/llvm/bin/clang++)
endif()
check_language(HIP)
if(CMAKE_HIP_COMPILER)
  set(CMAKE_HIP_STANDARD 17)
  enable_language(HIP)
  find_package(hip REQUIRED)
  set(LBB_ROCM ON)
endif()

find_package(Vulkan COMPONENTS glslc)
if(Vulkan_FOUND AND Vulkan_glslc_FOUND)
  set(LBB_VULKAN ON)
endif()

if(APPLE)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 17)
  execute_process(COMMAND xcrun -f metal RESULT_VARIABLE no_metal OUTPUT_QUIET ERROR_QUIET)
  if(NOT no_metal)
    set(LBB_METAL ON)
  endif()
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

# lbb_rocm(): after lbb_implementation, for one with .hip sources.
function(lbb_rocm)
  target_link_libraries(${LBB_TARGET} PRIVATE hip::amdhip64)
  target_compile_definitions(${LBB_TARGET} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__>)
  set_target_properties(${LBB_TARGET} PROPERTIES BUILD_RPATH ${HIP_LIB_INSTALL_DIR})
endfunction()

# lbb_amdgpu_code_objects(NAME SOURCE): after lbb_implementation, for one that starts its kernels without HIP. Compiles SOURCE with
# clang alone, for each gfx11 GPU among CMAKE_HIP_ARCHITECTURES, to LBB_CODE_OBJECTS/NAME-<version>.co, such as chain-110501.co for
# gfx1151. The binding loads the one for the GPU it finds.
function(lbb_amdgpu_code_objects name source)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/code-objects)
  file(MAKE_DIRECTORY ${dir})
  file(GLOB headers CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.h)
  foreach(gpu ${CMAKE_HIP_ARCHITECTURES})
    if(gpu MATCHES "^gfx(11)([0-9])([0-9])$")
      set(out ${dir}/${name}-${CMAKE_MATCH_1}0${CMAKE_MATCH_2}0${CMAKE_MATCH_3}.co)
      add_custom_command(OUTPUT ${out}
        COMMAND ${CMAKE_HIP_COMPILER} -x c++ --target=amdgcn-amd-amdhsa -mcpu=${gpu} -O3 -std=c++17 -nogpulib -ffp-contract=fast
                ${CMAKE_CURRENT_SOURCE_DIR}/${source} -o ${out}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${source} ${headers} VERBATIM)
      target_sources(${LBB_TARGET} PRIVATE ${out})
    endif()
  endforeach()
  target_compile_definitions(${LBB_TARGET} PRIVATE LBB_CODE_OBJECTS="${dir}")
endfunction()

# lbb_vulkan_shader(NAME SOURCE [glslc options...]): compiles SOURCE to NAME.spv.inc, a list of words
# for the binding to include: const uint32_t code[] =\n#include "NAME.spv.inc"\n;
# One source may be compiled several times with different names and -D options.
function(lbb_vulkan_shader name source)
  set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/${name}.spv.inc)
  file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/shaders)
  add_custom_command(OUTPUT ${out}
    COMMAND Vulkan::glslc -O --target-env=vulkan1.3 -mfmt=c ${ARGN} -MD -MF ${out}.d -o ${out} ${CMAKE_CURRENT_SOURCE_DIR}/${source}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${source} DEPFILE ${out}.d VERBATIM)
  target_sources(${LBB_TARGET} PRIVATE ${out})
  target_include_directories(${LBB_TARGET} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/shaders)
  target_link_libraries(${LBB_TARGET} PRIVATE Vulkan::Vulkan)
endfunction()

# lbb_metal_library(SOURCE [metal options...]): compiles SOURCE to a library that the binding loads from
# the path LBB_METALLIB. It is compiled again when a header beside it changes.
function(lbb_metal_library source)
  file(GLOB headers CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.h)
  set(out ${CMAKE_CURRENT_BINARY_DIR}/kernels.metallib)
  add_custom_command(OUTPUT ${out} COMMAND xcrun metal -O3 ${ARGN} -o ${out} ${CMAKE_CURRENT_SOURCE_DIR}/${source}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${source} ${headers} VERBATIM)
  add_custom_target(${LBB_TARGET}-metallib DEPENDS ${out})
  add_dependencies(${LBB_TARGET} ${LBB_TARGET}-metallib)
  target_compile_definitions(${LBB_TARGET} PRIVATE LBB_METALLIB="${out}")
  target_link_libraries(${LBB_TARGET} PRIVATE "-framework Metal" "-framework Foundation")
endfunction()

file(GLOB implementations CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/primitives/*/impl/*/CMakeLists.txt)
foreach(file ${implementations})
  get_filename_component(dir ${file} DIRECTORY)
  add_subdirectory(${dir})
endforeach()
