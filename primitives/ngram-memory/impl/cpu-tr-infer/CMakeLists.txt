if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(ngram_memory.cpp binding.cpp)
endif()
