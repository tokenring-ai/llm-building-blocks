if(CMAKE_CUDA_COMPILER)
  lbb_implementation(experts_strips_q8.cu gguf_strips.cpp strips.cpp binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
