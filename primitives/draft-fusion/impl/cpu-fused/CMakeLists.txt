if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  lbb_implementation(draft_fusion.cpp binding.cpp)
endif()
