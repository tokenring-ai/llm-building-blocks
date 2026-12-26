if(CMAKE_CUDA_COMPILER)
  lbb_implementation(q8_0_matmul.cu binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
