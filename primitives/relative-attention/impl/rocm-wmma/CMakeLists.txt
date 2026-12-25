if(LBB_ROCM)
  lbb_implementation(relative_attention_rocm.hip binding.cpp)
  lbb_rocm()
endif()
