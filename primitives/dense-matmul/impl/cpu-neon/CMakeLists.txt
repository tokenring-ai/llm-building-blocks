if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  lbb_implementation(dense_matmul.cpp binding.cpp)
endif()
