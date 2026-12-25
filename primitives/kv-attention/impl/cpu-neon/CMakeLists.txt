if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  lbb_implementation(kv_attention.cpp binding.cpp)
endif()
