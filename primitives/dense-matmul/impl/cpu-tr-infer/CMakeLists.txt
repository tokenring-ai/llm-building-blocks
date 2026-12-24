if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(dense_matmul.cpp binding.cpp)
endif()
