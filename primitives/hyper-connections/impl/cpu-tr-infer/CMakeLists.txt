if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(hyper_connections.cpp binding.cpp)
endif()
