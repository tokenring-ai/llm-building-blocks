if(LBB_ROCM)
  lbb_implementation(float_head.hip binding.cpp)
  lbb_rocm()
endif()
