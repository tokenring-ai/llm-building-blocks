if(LBB_ROCM)
  lbb_implementation(sk_rocm.hip binding.cpp)
  lbb_rocm()
endif()
