if(LBB_ROCM)
  lbb_implementation(kv_attention_rocm.hip binding.cpp)
  lbb_rocm()
endif()
