if(LBB_ROCM)
  lbb_implementation(transformer_xl_attention_rocm.hip binding.cpp)
  lbb_rocm()
endif()
