if(LBB_ROCM)
  lbb_implementation(kda_rocm.hip binding.cpp)
  lbb_rocm()
endif()
