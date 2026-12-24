if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(pooled_latent_attention.cpp binding.cpp)
endif()
