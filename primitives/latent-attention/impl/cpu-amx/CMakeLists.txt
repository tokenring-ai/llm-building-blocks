if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(latent_attention_amx.cpp binding.cpp)
endif()
