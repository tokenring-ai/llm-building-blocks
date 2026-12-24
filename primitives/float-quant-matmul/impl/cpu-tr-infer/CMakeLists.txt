if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(mx_matmul.cpp mx_strips.cpp binding.cpp)
endif()
