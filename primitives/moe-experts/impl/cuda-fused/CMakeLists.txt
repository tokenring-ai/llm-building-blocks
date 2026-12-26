if(CMAKE_CUDA_COMPILER)
  lbb_implementation(moe_step.cu binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
  # The card's conversion of two FP4 numbers is only in the architecture's "a" variant; without it NVFP4 takes a sixth longer for
  # up to 16 tokens.
  if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    set(architectures ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
  else()
    set(architectures ${CMAKE_CUDA_ARCHITECTURES})
  endif()
  list(TRANSFORM architectures REPLACE "^120(-|$)" "120a\\1")
  set_target_properties(${LBB_TARGET} PROPERTIES CUDA_ARCHITECTURES "${architectures}")
endif()
