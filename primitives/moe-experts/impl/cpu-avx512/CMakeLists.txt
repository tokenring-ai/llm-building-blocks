if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(moe_experts.cpp binding.cpp)
endif()
