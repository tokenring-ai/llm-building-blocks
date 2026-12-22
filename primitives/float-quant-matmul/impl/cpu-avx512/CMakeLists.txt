if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(float_quant_matmul.cpp binding.cpp)
endif()
