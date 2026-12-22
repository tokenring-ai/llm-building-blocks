if(LBB_ROCM)
  lbb_implementation(sinkhorn_rocm.hip binding.cpp)
  lbb_rocm()
endif()
