if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  lbb_implementation(gguf_rows.cpp gguf_strips.cpp binding.cpp)
endif()
