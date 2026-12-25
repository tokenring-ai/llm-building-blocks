if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(scaled_convolution.cpp binding.cpp)
endif()
