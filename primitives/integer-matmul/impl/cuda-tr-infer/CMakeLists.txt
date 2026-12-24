if(CMAKE_CUDA_COMPILER)
  lbb_implementation(integer_matmul.cu integer_few.cu integer_tiles.cu integer_strips.cpp binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
