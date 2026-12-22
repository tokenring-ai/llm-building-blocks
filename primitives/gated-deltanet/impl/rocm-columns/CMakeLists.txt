if(LBB_ROCM)
  lbb_implementation(gated_deltanet.hip binding.cpp)
  lbb_rocm()
endif()
