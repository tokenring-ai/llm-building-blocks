if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  lbb_implementation(products.cpp moe_experts.cpp strips.cpp binding.cpp)
endif()
