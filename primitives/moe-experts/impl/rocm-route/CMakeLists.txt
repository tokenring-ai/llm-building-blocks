if(LBB_ROCM)
  lbb_implementation(route_rocm.hip binding.cpp)
  lbb_rocm()
endif()
