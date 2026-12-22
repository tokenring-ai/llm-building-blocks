if(LBB_ROCM)
  lbb_implementation(kv_cache_quant_rocm.hip binding.cpp)
  lbb_rocm()
endif()
