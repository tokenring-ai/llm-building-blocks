if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(conformer_convolution.cpp binding.cpp)
endif()
