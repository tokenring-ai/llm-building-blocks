if(CMAKE_CUDA_COMPILER)
  lbb_implementation(bnb4_matmul_cuda.cu bnb4_strips.cpp binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
