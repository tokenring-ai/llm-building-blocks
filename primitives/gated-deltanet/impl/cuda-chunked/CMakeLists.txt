if(CMAKE_CUDA_COMPILER)
  lbb_implementation(gated_deltanet.cu binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
