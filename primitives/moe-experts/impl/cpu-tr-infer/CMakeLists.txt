if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(experts.cpp experts_quant.cpp experts_strips.cpp strips.cpp binding.cpp)
endif()
