if(LBB_ROCM)
  lbb_implementation(kvarn_cache_rocm.hip binding.cpp)
  lbb_rocm()
endif()
