if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(moe_step.cpp binding.cpp)
endif()
