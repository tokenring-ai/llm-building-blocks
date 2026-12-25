if(LBB_ROCM)
  lbb_implementation(hyper_connections_rocm.hip binding.cpp)
  lbb_rocm()
endif()
