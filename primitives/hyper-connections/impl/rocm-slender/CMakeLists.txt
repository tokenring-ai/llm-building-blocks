if(LBB_ROCM)
  lbb_implementation(hyper_connections_slender.hip binding.cpp)
  lbb_rocm()
endif()
