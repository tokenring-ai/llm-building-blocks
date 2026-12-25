if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  lbb_implementation(small_float_digits.cpp small_float_matmul.cpp binding.cpp)
endif()
