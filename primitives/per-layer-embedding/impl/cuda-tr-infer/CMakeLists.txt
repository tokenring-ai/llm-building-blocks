if(CMAKE_CUDA_COMPILER)
  lbb_implementation(per_layer_embedding_cuda.cu binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
