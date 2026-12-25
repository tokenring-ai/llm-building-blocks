if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  lbb_implementation(gated_deltanet.cpp binding.cpp)
endif()
