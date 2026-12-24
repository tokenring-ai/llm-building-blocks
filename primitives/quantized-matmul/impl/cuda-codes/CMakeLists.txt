if(CMAKE_CUDA_COMPILER)
  lbb_implementation(codes_matmul.cu codes_legacy.cu codes_k_few_bits.cu codes_k_more_bits.cu codes_iq_grids.cu codes_iq_values.cu binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
