if(LBB_ROCM)
  lbb_implementation(vhead_bitplane.hip binding.cpp)
  lbb_rocm()
endif()
