if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(short_convolution.cpp binding.cpp)
endif()
