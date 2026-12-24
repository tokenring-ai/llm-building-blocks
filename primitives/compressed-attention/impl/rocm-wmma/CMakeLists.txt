if(LBB_ROCM)
  lbb_implementation(compressed_attention_rocm.hip binding.cpp)
  lbb_rocm()
endif()
