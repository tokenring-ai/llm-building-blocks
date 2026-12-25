if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(bnb4_matmul.cpp binding.cpp)
endif()
