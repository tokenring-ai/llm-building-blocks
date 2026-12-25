if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(q8_0_matmul.cpp binding.cpp)
endif()
