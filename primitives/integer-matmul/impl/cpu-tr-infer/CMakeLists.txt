if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(integer_matmul.cpp integer_strips.cpp binding.cpp)
endif()
