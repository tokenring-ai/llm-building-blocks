if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(conv_subsampling.cpp binding.cpp)
endif()
