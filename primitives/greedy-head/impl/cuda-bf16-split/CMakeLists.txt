if(CMAKE_CUDA_COMPILER)
  lbb_implementation(float_head.cu binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
