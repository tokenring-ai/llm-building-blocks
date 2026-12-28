if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  lbb_implementation(q8_0_strips.cpp binding.cpp)
endif()
