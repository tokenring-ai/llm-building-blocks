if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(dense_ffn.cpp binding.cpp)
endif()
