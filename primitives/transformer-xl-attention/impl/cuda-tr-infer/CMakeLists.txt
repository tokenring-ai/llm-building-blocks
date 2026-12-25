if(CMAKE_CUDA_COMPILER)
  lbb_implementation(transformer_xl_attention_cuda.cu binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
