if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(transformer_xl_attention.cpp binding.cpp)
endif()
