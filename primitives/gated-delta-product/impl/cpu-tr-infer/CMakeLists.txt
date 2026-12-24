if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(gated_delta_product.cpp binding.cpp)
endif()
