if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(qwen_sparse_attention.cpp binding.cpp)
endif()
