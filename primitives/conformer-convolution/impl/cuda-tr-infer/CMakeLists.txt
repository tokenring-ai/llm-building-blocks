if(CMAKE_CUDA_COMPILER)
  lbb_implementation(conformer_convolution_cuda.cu binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
