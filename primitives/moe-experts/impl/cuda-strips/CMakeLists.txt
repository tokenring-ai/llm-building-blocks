if(CMAKE_CUDA_COMPILER)
  lbb_implementation(experts_strips.cu gguf_strips.cpp strips.cpp binding.cpp)
  target_link_libraries(${LBB_TARGET} PRIVATE CUDA::cudart_static)
endif()
