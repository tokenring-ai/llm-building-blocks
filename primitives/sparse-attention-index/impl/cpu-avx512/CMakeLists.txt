if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(sparse_index.cpp binding.cpp)
endif()
