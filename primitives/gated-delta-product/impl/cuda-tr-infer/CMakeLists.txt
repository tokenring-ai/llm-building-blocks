if(CMAKE_CUDA_COMPILER)
  lbb_implementation(gated_delta_product.cu binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
