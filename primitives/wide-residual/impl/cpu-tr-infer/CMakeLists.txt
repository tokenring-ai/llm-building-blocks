if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(wide_residual.cpp binding.cpp)
endif()
