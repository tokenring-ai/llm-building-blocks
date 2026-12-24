if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(rows_matmul.cpp iq1_strips.cpp binding.cpp)
endif()
