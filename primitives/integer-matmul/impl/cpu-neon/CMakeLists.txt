if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  lbb_implementation(integer_strips.cpp integer_matmul.cpp binding.cpp)
endif()
