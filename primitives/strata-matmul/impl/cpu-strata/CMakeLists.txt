if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(sk_cpu.cpp binding.cpp)
endif()
