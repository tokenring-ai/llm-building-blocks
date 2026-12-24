if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(experts.cpp experts_quant.cpp binding.cpp)
endif()
