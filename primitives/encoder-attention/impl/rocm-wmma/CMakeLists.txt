if(LBB_ROCM)
  lbb_implementation(encoder_attention_rocm.hip binding.cpp)
  lbb_rocm()
endif()
